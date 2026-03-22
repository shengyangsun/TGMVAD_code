from transformers import AutoTokenizer, AutoModelForCausalLM
from models.load_datasets import Text_Dataset
from torch.utils.data import DataLoader
import torch
import argparse
from tqdm import tqdm
import numpy as np
import time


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

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = return_agrs()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map="auto")

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    train_dataset = Text_Dataset(args=args, tokenizer=tokenizer, mode='Train', stage='summary')
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True, drop_last=False)

    output_list = []
    
    raw_messages = [{"role": "system", "content": 
                     '''Please summarize the following sentences into a single sentence of no more than 30 words. Please just output the summarized sentence without additional details or introductions, just one sentence!
                     '''}]

    for i, batch_data in tqdm(enumerate(train_loader)):
        inputs = batch_data['text_str'][0]
        labels = batch_data['label'].float()[0][1].item()
        video_name = batch_data['video_name'][0]

        new_messages = raw_messages.copy()
        new_messages.append({"role": "user", "content": inputs})

        input_ids = tokenizer.apply_chat_template(new_messages, add_generation_prompt=True,return_tensors="pt", truncation=True, max_length=4096).to(model.device)
        outputs = model.generate(
            input_ids,
            max_new_tokens=256,
            eos_token_id=terminators,
            do_sample=False,#True,
            temperature=0, #0.6,
            top_p=0.9,
        )

        response = outputs[0][input_ids.shape[-1]:]
        outputs = tokenizer.decode(response, skip_special_tokens=True)
        output_list.append({"video_name": video_name, "label": labels, "input": inputs, "output": outputs})
        print ("outputs = ", outputs, " label = ", labels, " video_name = ", video_name)

    np.save("outputs/SHT/stageI_text_summaries", output_list)
