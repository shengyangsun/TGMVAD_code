import torch
import os
import numpy as np
from torch.utils.data.dataset import Dataset
import random
from utils.utils import padding_feat
import glob

class Multimodal_Dataset(Dataset):
    def __init__(self, args, mode="Train"):
        self.dataset_name = args.dataset_name
        if self.dataset_name == "UCF":
            self.normal_flag = "Normal"
            self.num_crop = 10
        elif self.dataset_name == "XD":
            self.normal_flag = "_label_A"
            self.num_crop = 5
        elif self.dataset_name == "SHT":
            self.normal_flag = "_label_A"
            self.num_crop = 1
        self.root_dir = args.root_dir
        self.mode = mode
        self.num_seg = args.num_seg
        self.num_clips_per_seg = args.num_clips_per_seg
        self.max_text_len = args.max_text_len
        self.sample_type = args.sample_type
        self.fixed_segments = args.fixed_segments
        self.text_list_file = "data/" + args.dataset_name + "_Text_" + mode + ".list"
        self.rgb_list_file = "data/" + args.dataset_name + "_RGB_" + mode + ".list"
        self.flow_list_file = "data/" + args.dataset_name + "_Flow_" + mode + ".list"
        self.audio_list_file = "data/" + args.dataset_name + "_Audio_" + mode + ".list"
        self.parse_list()


    def parse_list(self):
        self.text_list = list(open(self.text_list_file))
        self.rgb_list = list(open(self.rgb_list_file))
        self.flow_list = list(open(self.flow_list_file))
        if self.dataset_name == "XD":
            self.audio_list = list(open(self.audio_list_file))
        else:
            self.audio_list = None

    def sample_index(self, feat_len):
        if self.sample_type == 'uniform':
            if (feat_len - self.num_clips_per_seg) // (self.num_seg + 1) < 1:
                move = 0
            else:
                move = np.random.randint((feat_len - self.num_clips_per_seg) // (self.num_seg + 1))
            chosen = np.linspace(0, feat_len - self.num_clips_per_seg, num=self.num_seg + 1, dtype=int) + move
            chosen = chosen.repeat(self.num_clips_per_seg).reshape([-1, self.num_clips_per_seg]) + np.arange(0, self.num_clips_per_seg, 1, dtype=int)
        else:
            chosen = np.linspace(0, feat_len - self.num_clips_per_seg, num=self.num_seg + 1, dtype=int)
            chosen = chosen.repeat(self.num_clips_per_seg).reshape([-1, self.num_clips_per_seg]) + np.arange(0, self.num_clips_per_seg, 1, dtype=int)
            if chosen[1, 0] - chosen[0, 0] == 0:
                move = 0
            else:
                move = np.random.randint(0, chosen[1, 0] - chosen[0, 0], [self.num_seg + 1]).repeat(self.num_clips_per_seg).reshape([-1, self.num_clips_per_seg])
            chosen = chosen + move
        chosen = chosen.reshape([-1])
        return chosen[:self.num_seg * self.num_clips_per_seg]

    def feat_process(self, video_feature, fixed_segments=-1):
        if fixed_segments == -1:
            fixed_segments = self.fixed_segments
        new_feat = np.zeros((fixed_segments, video_feature.shape[1])).astype(np.float32)
        r = np.linspace(0, len(video_feature), fixed_segments + 1, dtype=np.int32)
        for i in range(fixed_segments):
            if r[i] != r[i + 1]:
                new_feat[i, :] = np.mean(video_feature[r[i]:r[i + 1], :], 0)
            else:
                new_feat[i:i + 1, :] = video_feature[r[i]:r[i] + 1, :]
        return new_feat

    def feat_concat(self, feat_cat, feat, start_id, end_id):
        if start_id != -1:
            cut_feat = feat[start_id:end_id+1, :]
        else:
            cut_feat = feat
        if feat_cat.shape[0] > 0:
            feat_cat = np.concatenate((feat_cat, cut_feat), axis=0)
        else:
            feat_cat = cut_feat
        return feat_cat

    def __len__(self):
        return len(self.rgb_list)

    def __getitem__(self, index):
        if self.dataset_name == "SHT":
            video_name = self.rgb_list[index].strip('\n').split('/')[-2]
        else:
            video_name = self.rgb_list[index].strip('\n').split('/')[-1][:-11]
        if self.mode == "Test":
            text_str_cat = ""
            rgb_path = os.path.join(self.root_dir, self.rgb_list[index])
            text_path = os.path.join(self.root_dir, self.text_list[index//self.num_crop])
            if (self.dataset_name == "UCF") or (self.dataset_name == "SHT"):
                flow_path = os.path.join(self.root_dir, self.flow_list[index])
            else:
                flow_path = os.path.join(self.root_dir, self.flow_list[index])
            f_rgb = np.array(np.load(rgb_path.strip('\n')), dtype=np.float32)
            f_text = np.load(text_path.strip('\n'), allow_pickle=True)
            f_flow = np.array(np.load(flow_path.strip('\n')), dtype=np.float32)
            
            text_list, timestamps = [], []
            if (self.dataset_name == "XD") or (self.dataset_name == "SHT"):
                f_audio = torch.randn(f_rgb.shape[0],128, dtype=torch.float32)
            text_feat_cat = np.array([]) 
            for elem_i in range(len(f_text)):
                text_elem = f_text[elem_i]
                start_clip_id, end_clip_id = text_elem['clipstamps'][0], text_elem['clipstamps'][1]
                text_str = text_elem['sentence']
                if text_str[-1] != '.':
                    text_str = text_str + "."
                text_str_cat = text_str_cat + text_str

                text_list.append(text_str)
                timestamps.append((start_clip_id, end_clip_id))
                text_feat = text_elem['feature'].reshape(1, -1).repeat(end_clip_id-start_clip_id+1, axis=0)
                text_feat_cat = self.feat_concat(text_feat_cat, text_feat, -1, -1)

            text_feat_cat = self.feat_process(text_feat_cat, fixed_segments=f_rgb.shape[0])
            f_flow = self.feat_process(f_flow, fixed_segments=f_rgb.shape[0])

            ret = {"rgb_feat": f_rgb, "flow_feat": f_flow, "text_feat": text_feat_cat,
                   "video_name": video_name, 'timestamps':timestamps, 'text_list':text_list}
            
            if (self.dataset_name == "XD") or (self.dataset_name == "SHT"):
                ret["audio_feat"] = f_audio

            return ret

        if self.dataset_name == "SHT":
            if len(self.rgb_list[index].split('/')[-2].split('_')[-1]) == 4:
                label = 1.0
            else:
                label = 0.0
        else:
            if self.normal_flag in self.rgb_list[index]:
                label = 0.0
            else:
                label = 1.0
        

        rgb_path = os.path.join(self.root_dir, self.rgb_list[index])
        text_path = os.path.join(self.root_dir, self.text_list[index//self.num_crop])
        f_rgb = np.array(np.load(rgb_path.strip('\n')), dtype=np.float32)
        f_text = np.load(text_path.strip('\n'), allow_pickle=True)
        if (self.dataset_name == "UCF") or (self.dataset_name == "SHT"):
            flow_path = os.path.join(self.root_dir, self.flow_list[index])
            f_flow = np.array(np.load(flow_path.strip('\n')), dtype=np.float32)
        else:
            flow_path = os.path.join(self.root_dir, self.flow_list[index])
            f_flow = np.array(np.load(flow_path.strip('\n')), dtype=np.float32)
        if (self.audio_list != None):
            audio_path = os.path.join(self.root_dir, self.audio_list[index//self.num_crop])
            f_audio = np.array(np.load(audio_path.strip('\n')), dtype=np.float32)
        f_flow = self.feat_process(f_flow, fixed_segments=f_rgb.shape[0])
        if (self.dataset_name == "XD")  or (self.dataset_name == "SHT"):
            f_audio = torch.randn(f_rgb.shape[0],128, dtype=torch.float32)
        if (len(f_text) <= self.num_clips_per_seg):
            f_text = f_text.repeat((self.num_clips_per_seg // len(f_text)) + 1, axis = 0)
        indexes = self.sample_index(len(f_text))
        indexes = indexes.reshape(self.num_seg, self.num_clips_per_seg)

        rgb_list, flow_list, audio_list, text_feat_list, text_str_list = [], [], [], [], []
        for seg_i in range(self.num_seg):
            text_feat_cat, rgb_cat, flow_cat, audio_cat = np.array([]), np.array([]), np.array([]), np.array([])
            for clip_i in range(self.num_clips_per_seg):
                text_elem = f_text[indexes[seg_i, clip_i]]
                start_clip_id, end_clip_id = text_elem['clipstamps'][0], text_elem['clipstamps'][1]
                rgb_cat = self.feat_concat(rgb_cat, f_rgb, start_clip_id, end_clip_id)
                flow_cat = self.feat_concat(flow_cat, f_flow, start_clip_id, end_clip_id)
                text_feat = text_elem['feature'].reshape(1, -1).repeat(end_clip_id-start_clip_id+1, axis=0)
                text_feat_cat = self.feat_concat(text_feat_cat, text_feat, -1, -1)
                if (self.audio_list != None) or (self.dataset_name == "SHT"):
                    audio_cat = self.feat_concat(audio_cat, f_audio, start_clip_id, end_clip_id)
            rgb_cat = self.feat_process(rgb_cat)
            flow_cat = self.feat_process(flow_cat)
            text_feat_cat = self.feat_process(text_feat_cat)
            if audio_cat.shape[0] > 0:
                audio_cat = self.feat_process(audio_cat)
                audio_list.append(audio_cat)
            rgb_list.append(rgb_cat)
            flow_list.append(flow_cat)
            text_feat_list.append(text_feat_cat)

        ret = {"rgb_feat": np.array(rgb_list), "flow_feat": np.array(flow_list), "audio_feat": np.array(audio_list), #"text_str": text_str_list,
               "text_feat": np.array(text_feat_list), "label": label}
        return ret


class Text_Dataset(Dataset):
    def __init__(self, args, tokenizer, mode="Train", stage='None'):
        self.tokenizer = tokenizer
        self.dataset_name = args.dataset_name
        self.num_sentences = args.num_sentences
        self.stage = stage
        if self.dataset_name == "UCF":
            self.normal_flag = "Normal"
            self.num_crop = 10
        elif self.dataset_name == "XD":
            self.normal_flag = "_label_A"
            self.num_crop = 5
        elif self.dataset_name == "SHT":
            self.normal_flag = "_label_A"
            self.num_crop = 1
        elif self.dataset_name == "SST2":
            splits = {'train': 'train-00000-of-00001.parquet', 
                'validation': 'validation-00000-of-00001.parquet', 
                'test': 'test-00000-of-00001.parquet'}
            train = pd.read_parquet(dataset_root + splits["train"])
            test = pd.read_parquet(dataset_root + splits["test"])
            dataset = DatasetDict({'train': Dataset.from_pandas(train), 
                       'validation': Dataset.from_pandas(validation), 
                       'test': Dataset.from_pandas(test)})
            if mode=="Train":
                self.text_list = list(dataset['train']['sentence'])
                self.label_list = list(dataset['train']['label'])
            else:
                self.text_list = list(dataset['test']['sentence'])
                self.label_list = list(dataset['test']['label'])
        self.root_dir = args.root_dir
        self.mode = mode
        self.text_list_file = "data/" + args.dataset_name + "_Text_" + mode + ".list"
        self.rgb_list_file = "data/" + args.dataset_name + "_RGB_" + mode + ".list"
        self.parse_list()

    def parse_list(self):
        if self.dataset_name == "SST2":
            return
        self.text_list = list(open(self.text_list_file))
        self.rgb_list = list(open(self.rgb_list_file))

    def __len__(self):
        return len(self.text_list)

    def __getitem__(self, index):

        ret = {"video_name": "N/A", "text_str": self.text_list[index], "label":self.label_list[index]}
        return ret
        text_path = os.path.join(self.root_dir, self.text_list[index])
        if self.mode == "Test":
            rgb_path = os.path.join(self.root_dir, self.rgb_list[index * self.num_crop])
            f_rgb = np.load(rgb_path.strip('\n'), allow_pickle=True)
            n_clips = f_rgb.shape[0]

        f_text = np.load(text_path.strip('\n'), allow_pickle=True)
        video_name = text_path.strip('\n').split('/')[-1][:-4]
        if self.normal_flag in text_path:
            label = [1.0, 0.0]
        else:
            label = [0.0, 1.0]
        if self.stage == "summary":
            text_str_list, timesteps = '', [] 
        else:
            text_str_list, timesteps = [], []
        for elem_i in range(len(f_text)):
            text_elem = f_text[elem_i]
            if self.mode == "Test":
                start_clip_id, end_clip_id = text_elem['clipstamps'][0], text_elem['clipstamps'][1]
                timesteps.append((start_clip_id, end_clip_id))
            text_str = text_elem['sentence']
            if self.stage == "summary":
                text_str_list = text_str_list + text_str
            else:
                text_str_list.append(text_str)

        if (self.mode == "Train") and (self.stage != "summary") and (self.stage != "annotation"):
            idx_list = np.linspace(0, len(text_str_list) - 1, self.num_sentences, dtype=np.int32)
            texts = [text_str_list[i] for i in idx_list]
        else:
            texts = text_str_list

        if (self.stage == "summary") or (self.stage == "annotation"):
            text_tokens = texts
        else:
            text_tokens = self.tokenizer.batch_encode_plus(
                texts,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
        ret = {"video_name": video_name, "text_str": text_tokens, "label":np.array(label)}
        if self.mode == "Test":
            ret["n_clips"] = n_clips
            ret["timesteps"] = timesteps
            
        return ret
    
class Text_Dataset_Supervised(Dataset):
    def __init__(self, args, tokenizer):
        self.tokenizer = tokenizer
        self.dataset_name = args.dataset_name

        annotation_data = np.load(args.annotation_npy_path, allow_pickle=True).tolist()
        normal_sentences_list, abnormal_sentences_list = [], []
        for elem in annotation_data:
            for text, score in zip(elem['sentence_list'], elem['score_list']):
                if score > args.abnormal_threshold:
                    abnormal_sentences_list.append(text)
                elif score < args.normal_threshold:
                    normal_sentences_list.append(text)
        
        path_list = glob.glob(os.path.join(args.stageIII_generation_dir, '*.npy'))
        for file_path in path_list:
            if "stageIII_text_generation.npy" in file_path:
                continue
            tmp_list = np.load(file_path, allow_pickle=True).tolist()
            for item in tmp_list:
                abnormal_sentences_list.append(item)

        self.label_list = [0.0] * len(normal_sentences_list) + [1.0] * len(abnormal_sentences_list)
        self.sentence_list = normal_sentences_list + abnormal_sentences_list
        
    def __len__(self):
        return len(self.sentence_list)

    def __getitem__(self, index):
 
        return self.sentence_list[index], self.label_list[index]





