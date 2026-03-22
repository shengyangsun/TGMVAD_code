import json
import math
import os
import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from scipy.spatial.distance import cosine
import argparse
from utils.utils import AverageMeter
from transformers import AdamW, AutoModel, AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from models.load_datasets import Text_Dataset, Text_Dataset_Supervised
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from utils.utils import eval
from accelerate import Accelerator

def setup_seed(seed):        
    torch.manual_seed(seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def return_agrs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--eval_epochs', type=int, default=1)
    parser.add_argument('--num_sentences', type=int, default=20)
    parser.add_argument('--workers', default=8, help='number of workers in dataloader')
    parser.add_argument('--max_epoch', type=int, default=5000)
    parser.add_argument('--dataset_name', default='SHT')
    parser.add_argument('--train_strategy', default='MIL', help="MIL / Supervised")
    parser.add_argument('--saved_model_dir', default='/d242/ssy/code/tmm-main/ckpt/Bert')
    parser.add_argument('--root_dir', default='/d242/ssy')

    parser.add_argument('--abnormal_threshold', type=int, default=0.7)
    parser.add_argument('--normal_threshold', type=int, default=0.3)
    parser.add_argument('--annotation_npy_path', default='outputs/XD/stageII_text_annotation_sampling_10_ICL_sentences_40/stageII_text_annotation.npy')
    parser.add_argument('--stageIII_generation_dir', default='outputs/XD/stageIII_text_generation_ICL_sentences_40')

    args = parser.parse_args()
    return args


if __name__ == '__main__':

    args = return_agrs()
    setup_seed(args.seed)
    root_dir = '/d242/ssy/data/bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(root_dir, model_max_length=512)
    if args.train_strategy == "MIL":
        train_dataset = Text_Dataset(args=args, tokenizer=tokenizer, mode='Train')
    elif args.train_strategy == "Supervised":
        train_dataset = Text_Dataset_Supervised(args=args, tokenizer=tokenizer)

    test_dataset = Text_Dataset(args=args, tokenizer=tokenizer, mode='Test')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False)
    model = AutoModelForSequenceClassification.from_pretrained(root_dir, num_labels=2)
    optimizer = AdamW(params=model.parameters(), lr=args.lr)

    accelerator = Accelerator()

    num_epochs = args.max_epoch
    num_training_steps = num_epochs * len(train_loader)
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=num_training_steps
    )
    train_loader, model, optimizer, lr_scheduler = accelerator.prepare(train_loader, model, optimizer, lr_scheduler)

    BCE_loss = torch.nn.BCELoss()
    total_loss_meter = AverageMeter()
    total_iter = len(train_loader)

    if args.dataset_name == "UCF":
        gt = np.load('data/ucf_gt_cat.npy')
    elif args.dataset_name == "XD":
        gt = np.load('data/XD_gt.npy')
    elif args.dataset_name == "SHT":
        gt = np.load('data/SHT_gt.npy')
    
    AP_flag = args.dataset_name == "XD"
    best_result = 0
    best_epoch = 0

    for epoch_i in range(args.max_epoch):
        model.train()
        for i, batch_data in enumerate(train_loader):
            if args.train_strategy == "MIL":

                inputs = batch_data['text_str']
                labels = batch_data['label'].float()
                x = {k: v.view(args.batch_size * args.num_sentences, -1) for k, v in inputs.items()}
                outputs = model(**x)[0]
                outputs = outputs.view(args.batch_size, args.num_sentences, -1)
                outputs = F.softmax(outputs, dim=-1)

                outputs_abnormal = outputs[:, :, 1]
                labels = labels[:, 1]
                score_topk, _ = torch.topk(outputs_abnormal, k=int(outputs_abnormal.shape[1] // 16 + 1), dim=-1, largest=True)
                outputs = torch.mean(score_topk, dim=-1)
                
            elif args.train_strategy == "Supervised":
                sentence_list = batch_data[0]
                labels = batch_data[1].float().to(model.device)

                text_tokens = tokenizer.batch_encode_plus(
                    sentence_list,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )

                outputs = model(**{k: v.to(model.device) for k, v in text_tokens.items()})[0]
                outputs = F.softmax(outputs, dim=-1)[:, 1] #abnormal

            loss = BCE_loss(outputs, labels)
            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            
            accelerator.wait_for_everyone()
            total_loss_meter.update(loss.item(), args.batch_size)
            accelerator.print (f"Current batch: {epoch_i}, Current batch: [{i+1}]/[{total_iter}], Loss: {total_loss_meter.val:.4f}({total_loss_meter.avg:.4})")
        
        if (epoch_i % args.eval_epochs == 0) and accelerator.is_main_process:
            pred = []
            model.eval()
            with torch.no_grad():
                for i, batch_data in tqdm(enumerate(test_loader)):
                    inputs = batch_data['text_str']
                    video_name = batch_data['video_name']
                    n_clips = batch_data['n_clips'].item()
                    timesteps = batch_data['timesteps']
                    scores = np.zeros(n_clips, dtype=np.float32)
                    x = {k: v.view(-1, 512) for k, v in inputs.items()}
                    outputs = model(**{k: v.to(model.device) for k, v in x.items()})[0]
                    outputs = F.softmax(outputs, dim=-1)
                    outputs_abnormal = outputs[:, 1].cpu().numpy()
                    assert len(timesteps) == outputs_abnormal.shape[0]
                    for time_i in range(len(timesteps)):
                        start_clip, end_clip = timesteps[time_i][0], timesteps[time_i][1]
                        scores[start_clip:end_clip] = outputs_abnormal[time_i]
                    pred.extend(scores)
            result = eval(np.repeat(pred, 16), list(gt), AP=AP_flag)
            if result > best_result:
                 best_epoch = epoch_i
                 best_result = result
                 accelerator.save_model(model, args.saved_model_dir + "_" + args.dataset_name)
                 print ("save finished.")
            accelerator.print ('Epoch {}/{}: test_result:{:.4}\n'.format(epoch_i, args.max_epoch, result))
            accelerator.print ('Best Performance in Epoch {}: test_result:{:.4}\n'.format(best_epoch, best_result))
        




