import sys
from torch.utils.data import DataLoader
import torch.optim as optim
import torch
import time
import math
import numpy as np
import random
import os
from models.MultimodalTransformer import MultimodalTransformer
from train_test import train, test
import utils.option
from utils.utils import Prepare_logger, cosine_scheduler
from models.load_datasets import Multimodal_Dataset
from torch.utils.tensorboard import SummaryWriter
from models.bert_extractor import Text2Feature
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, AutoModelForSequenceClassification


def setup_seed(seed):        
    torch.manual_seed(seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    global logger
    torch.multiprocessing.set_start_method('spawn')
    args = utils.option.parser.parse_args()
    logger = Prepare_logger(eval=False)
    logger.info(args)

    if args.enable_tensorboard:
        tensorboard_saved_path = 'outputs/tensorboard/'+args.tensorboard_log_name
        if not os.path.exists(tensorboard_saved_path):
            os.mkdir(tensorboard_saved_path)
        writer = SummaryWriter(tensorboard_saved_path)
    else:
        writer = None 

    if args.dataset_name == "UCF":
        n_test_crop = 10
        metric_name = "AUCROC"
    elif args.dataset_name == "XD":
        n_test_crop = 5
        metric_name = "AP"
    elif args.dataset_name == "SHT":
        n_test_crop = 1
        metric_name = "AUCROC"

    train_dataset = Multimodal_Dataset(args=args, mode='Train')
    test_dataset = Multimodal_Dataset(args=args, mode='Test')

    n_gpus = torch.cuda.device_count()
    train_sampler, test_sample = None, None
    model_MT = MultimodalTransformer(args)
    if args.DDP:
        args.lr = args.lr * n_gpus
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ['WORLD_SIZE'])
            print(f"RANK and WORLD_SIZE in environ: {rank}/{world_size}")
        else:
            rank = -1
            world_size = -1
            
        torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
        torch.cuda.set_device(args.local_rank)
        device=torch.device("cuda", args.local_rank)
        model_MT.to(device)
        seed = args.seed + dist.get_rank()
        model_MT = torch.nn.parallel.DistributedDataParallel(model_MT, device_ids=[args.local_rank], broadcast_buffers=False, find_unused_parameters=True)#False)
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
        test_sampler = torch.utils.data.SequentialSampler(test_dataset)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, sampler=train_sampler)
        test_loader = DataLoader(test_dataset, batch_size=n_test_crop,  num_workers=args.workers, pin_memory=True, drop_last=False, sampler=test_sampler)
    else:
        seed = args.seed
        model_MT = MultimodalTransformer(args).cuda()
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=n_test_crop, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False)

    if args.enable_LLM:
        llm_device=torch.device("cuda", dist.get_rank())

        tokenizer, llama_model = None, None
        
        bert_model_path = os.path.join(args.root_dir, args.bert_model_id)
        bert_model = AutoModelForSequenceClassification.from_pretrained(bert_model_path, num_labels=2).to(llm_device)
        bert_tokenizer = AutoTokenizer.from_pretrained(bert_model_path, model_max_length=512)
        bert_model.eval()
    else:
        tokenizer, llama_model = None, None
        bert_tokenizer, bert_model = None, None

    optimizer_MT = optim.SGD(model_MT.parameters(), lr=args.lr, weight_decay=0.0005)

    setup_seed(seed)
    
    if args.dataset_name == "UCF":
        gt = np.load('data/ucf_gt_cat.npy')
    elif args.dataset_name == "XD":
        gt = np.load('data/XD_gt.npy')
    if args.dataset_name == "SHT":
        gt = np.load('data/SHT_gt.npy')

    if writer != None:
        test_result = 0
        writer.add_scalar(metric_name, test_result, 0)

    if args.test_only:
        state_dict = torch.load(args.model_path)
        model_MT.load_state_dict(state_dict, True)
        model_MT.eval()
        result = test(args, test_loader, model_MT, gt, args.dataset_name, tokenizer, llama_model, bert_tokenizer, bert_model)
        print ("auc/AP = ", result)
        sys.exit()


    if not os.path.exists('./ckpt'):
        os.makedirs('./ckpt')

    criterion = torch.nn.BCELoss()
    
    best_test_result = 0
    best_epoch = 0
    cnt_iteration = 0

    for epoch in range(args.max_epoch):
        st = time.time()

        total_loss, cnt_iteration = train(args, train_loader, model_MT, optimizer_MT, criterion, logger, 
                                          tokenizer, llama_model, bert_tokenizer, bert_model, writer, cnt_iteration)
        torch.cuda.synchronize()

        test_result = test(args, test_loader, model_MT, gt, args.dataset_name, tokenizer, llama_model, bert_tokenizer, bert_model)
        if writer != None:
            writer.add_scalar(metric_name, test_result, epoch+1)
        if dist.get_rank() == 0:
            if test_result > best_test_result:
                best_test_result = test_result
                best_epoch = epoch
                if args.DDP and (dist.get_rank() == 0):
                    torch.save(model_MT.state_dict(), './ckpt/' + args.tip+args.dataset_name + '_epoch{}_{:.4}_DDP'.format(epoch, test_result) + '.pkl')
                elif args.DDP == False:
                    torch.save(model_MT.state_dict(), './ckpt/' + args.tip+args.dataset_name + '_epoch{}_{:.4}'.format(epoch, test_result) + '.pkl')
        
            logger.info('total_loss:{:.4}\n'.format(total_loss))
            logger.info(
                'Epoch {}/{}: test_auc:{:.4}\n'.format(epoch, args.max_epoch, test_result))
            logger.info('Best Performance in Epoch {}: test_auc:{:.4}\n'.format(best_epoch, best_test_result))
