import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from models.load_datasets import Text_Dataset
from torch.utils.data import DataLoader
import torch
import argparse
from tqdm import tqdm
import numpy as np

import time

def is_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

def random_sampling(sentence_list, num):
    random_permutation = np.random.permutation(len(sentence_list))[:num]
    sampled_sentences = [sentence_list[idx] for idx in random_permutation]
    return sampled_sentences, random_permutation[:num]
    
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

    parser.add_argument('--model_id', default="/d242/ssy/data/Meta-Llama-3-8B-Instruct")
    parser.add_argument('--num_sampling', type=int, default=10)
    parser.add_argument('--num_ICL_sentences', type=int, default=40) #num_ICL_sentences normal sentences and num_ICL_sentences abnormal sentences
    parser.add_argument('--beg_id', type=int, default=0)
    parser.add_argument('--end_id', type=int, default=0)

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = return_agrs()

    output_dir = "outputs/" + args.dataset_name + "/stageII_text_annotation_sampling_{}_ICL_sentences_{}".format(args.num_sampling, args.num_ICL_sentences)

    summary_npy_path = "outputs/" + args.dataset_name + "/stageI_text_summaries.npy"

    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    
    output_path = os.path.join(output_dir, "{}_{}.npy".format(args.beg_id, args.end_id))

    train_dataset = Text_Dataset(args=args, tokenizer=None, mode='Train', stage='annotation') #1568
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map="auto")
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    summary_data = np.load(summary_npy_path, allow_pickle=True).tolist()
    normal_sentences_list, abnormal_sentences_list = [], []
    for elem in summary_data:
        if elem['label'] > 0:
            abnormal_sentences_list.append(elem['output'])
        else:
            normal_sentences_list.append(elem['output'])

    output_list = []

    raw_prompt = "Each element in the following list contains a description of a video and the corresponding anomaly score. The anomaly score indicates the probability of an anomalous event occurring in the video. Just complete the last space of the correct anomaly score.\n" #correctness

    total_time = 0.0
    cnt = 0

    for i, batch_data in tqdm(enumerate(train_loader)):
        if (i < args.beg_id) or (i >= args.end_id):
            continue
        inputs = batch_data['text_str']
        video_label = batch_data['label'].float()[0][1].item()
        video_name = batch_data['video_name'][0]

        video_dict = {"video_name": video_name, "video_label": video_label, "sentence_list": [], "score_list": []}

        for text_str in inputs:
            text_str = text_str[0]
            temp_score_list = []

            if video_label < 1:
                video_dict['sentence_list'].append(text_str)
                video_dict['score_list'].append(0.0)
                continue

            for rs_i in range(args.num_sampling): #the number of sampling is num_sampling
                prompts = raw_prompt
                abnormal_sentences, _ = random_sampling(abnormal_sentences_list, args.num_ICL_sentences)
                normal_sentences, _ = random_sampling(normal_sentences_list, args.num_ICL_sentences)
                sampled_sentences, sampled_idx = random_sampling(abnormal_sentences + normal_sentences, len(abnormal_sentences) + len(normal_sentences))
                labels = [1] * len(abnormal_sentences) + [0] * len(normal_sentences)
                label_list = [labels[idx] for idx in sampled_idx]
                for sample, label in zip(sampled_sentences, label_list):
                    prompts = prompts + "Video description: " + sample + " | Anomaly score: " + "{:.1f}".format(label) + "\n"
                prompts = prompts + "Video description: " + text_str + " | Anomaly score: "
      
                raw_messages = [{"role": "system", "content": prompts}]
                input_ids = tokenizer.apply_chat_template(raw_messages, add_generation_prompt=True, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
                outputs = model.generate(
                    input_ids,
                    max_new_tokens=256,
                    eos_token_id=terminators,
                    do_sample=False,#True,
                    temperature=0.6,
                    top_p=0.9,
                    )
                response = outputs[0][input_ids.shape[-1]:]
                outputs = tokenizer.decode(response, skip_special_tokens=True)

                if is_float(outputs):
                    temp_score_list.append(float(outputs))
                else:
                    if is_float(outputs.split(' ')[-1]):
                        temp_score_list.append(float(outputs.split(' ')[-1]))

            if len(temp_score_list) > 0:
                video_dict['sentence_list'].append(text_str)
                video_dict['score_list'].append(np.mean(temp_score_list))

        output_list.append(video_dict)
        np.save(output_path, output_list)