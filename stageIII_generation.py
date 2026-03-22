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
    parser.add_argument('--root_dir', default='/d242/ssy')
    parser.add_argument('--model_id', default="/d242/ssy/data/Meta-Llama-3-8B-Instruct")
    parser.add_argument('--num_ICL_sentences', type=int, default=40) #num_ICL_sentences normal sentences and num_ICL_sentences abnormal sentences
    parser.add_argument('--beg_id', type=int, default=0)
    parser.add_argument('--end_id', type=int, default=100)

    parser.add_argument('--abnormal_threshold', type=int, default=0.7)
    parser.add_argument('--normal_threshold', type=int, default=0.3)

    parser.add_argument('--gen_style', default='abnormal', help='abnormal / normal')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = return_agrs()

    annotation_npy_path = "outputs/" + args.dataset_name + "/stageII_text_annotation_sampling_10_ICL_sentences_40/stageII_text_annotation.npy"
    annotation_data = np.load(annotation_npy_path, allow_pickle=True).tolist()
    normal_sentences_list, abnormal_sentences_list = [], []
    for elem in annotation_data:
        for text, score in zip(elem['sentence_list'], elem['score_list']):
            if score > args.abnormal_threshold:
                abnormal_sentences_list.append(text)
            elif score < args.normal_threshold:
                normal_sentences_list.append(text)

    output_dir = "outputs/" + args.dataset_name + "/stageIII_text_generation_ICL_sentences_{}".format(args.num_ICL_sentences)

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

    output_list = []

    raw_prompt = "Each element in the following list contains a description of a video snippet whose category is abnormal events. Just generate one sentence in the same category as the above sentences.\n"

  

    for idx_i in tqdm(range(args.beg_id, args.end_id)):

        gen_success = False
        while not gen_success:
            prompts = raw_prompt
            if args.gen_style == "abnormal":
                sampled_sentences, _ = random_sampling(abnormal_sentences_list, args.num_ICL_sentences)
            else:
                sampled_sentences, _ = random_sampling(normal_sentences_list, args.num_ICL_sentences)
            for ex_i, sample in enumerate(sampled_sentences):
                prompts = prompts + "Example " + str(ex_i+1) + ": " + sample + "\n"
            prompts = prompts + "Example " + str(args.num_ICL_sentences+1) + ": "
            
            raw_messages = [{"role": "user", "content": prompts}]
            input_ids = tokenizer.apply_chat_template(raw_messages, add_generation_prompt=True, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
            outputs = model.generate(
                input_ids,
                max_new_tokens=256,
                eos_token_id=terminators,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                )
            response = outputs[0][input_ids.shape[-1]:]
            outputs = tokenizer.decode(response, skip_special_tokens=True)
            outputs = outputs.split('\n')[-1]

            if ("me know" in outputs) or ("cannot generate" in outputs) or ("sentence" in outputs):
                print ("output = ", outputs, " | reject.")
            else:
                gen_success = True
                print ("output = ", outputs, " | accept.")
                output_list.append(outputs)
                np.save(output_path, output_list)

    np.save(output_path, output_list)