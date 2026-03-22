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
from models.load_datasets import Text_Dataset
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from utils.utils import eval
from accelerate import Accelerator
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator

from safetensors import safe_open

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
    parser.add_argument('--lr', type=int, default=5e-5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--eval_epochs', type=int, default=1)
    parser.add_argument('--num_sentences', type=int, default=20)
    parser.add_argument('--workers', default=8, help='number of workers in dataloader')
    parser.add_argument('--max_epoch', type=int, default=5000)
    parser.add_argument('--dataset_name', default='SHT')
    parser.add_argument('--train_strategy', default='MIL')
    parser.add_argument('--root_dir', default='/d242/ssy')
    parser.add_argument('--saved_model_dir', default='/d242/ssy/code/tmm-main/ckpt/Bert_SHT63')
    args = parser.parse_args()
    return args


if __name__ == '__main__':

    args = return_agrs()
    setup_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.saved_model_dir, model_max_length=512)
    test_dataset = Text_Dataset(args=args, tokenizer=tokenizer, mode='Test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True, drop_last=False)
    device = torch.device("cuda")
    model = AutoModelForSequenceClassification.from_pretrained(args.saved_model_dir, num_labels=2)
    model.to(device)

    saved_dir = "outputs/" + args.dataset_name + "/text_scores/"
    if not os.path.exists(saved_dir):
        os.mkdir(saved_dir)

    if args.dataset_name == "UCF":
        gt = np.load('data/ucf_gt_cat.npy')
    elif args.dataset_name == "XD":
        gt = np.load('data/XD_gt.npy')
    elif args.dataset_name == "SHT":
        gt = np.load('data/SHT_gt.npy')
    
    AP_flag = args.dataset_name == 'XD'
   
    pred = []
    model.eval()
    gt_start = 0
    with torch.no_grad():
        for i, batch_data in tqdm(enumerate(test_loader)):
            inputs = batch_data['text_str']
            video_name = batch_data['video_name'][0]
            n_clips = batch_data['n_clips'].item()
            timesteps = batch_data['timesteps']
            scores = np.zeros(n_clips, dtype=np.float32)
            if (args.dataset_name == "XD") and (len(timesteps) > 500):
                x = {k: v.view(-1, 512) for k, v in inputs.items()}
                x = {k: v.to(model.device) for k, v in x.items()}
                for time_i in range(len(timesteps)):
                    outputs = model(**{"input_ids":x["input_ids"][time_i,:].view(1,-1), "token_type_ids":x["token_type_ids"][time_i,:].view(1,-1), "attention_mask":x["attention_mask"][time_i,:].view(1,-1)})[0]
                    outputs = F.softmax(outputs, dim=-1)
                    outputs_abnormal = outputs[:, 1].cpu().numpy()
                    start_clip, end_clip = timesteps[time_i][0], timesteps[time_i][1]
                    scores[start_clip:end_clip] = outputs_abnormal
            else:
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
    print ("result: ", result)  



