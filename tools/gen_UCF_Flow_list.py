data_root = "/ssd2/ssy/datasets/UCF/UCF_Flow/"

saved_file_path_train = "/data/ssy/code/LLM_MultiModal_VAD/data/UCF_Flow_Train.list"
saved_file_path_test = "/data/ssy/code/LLM_MultiModal_VAD/data/UCF_Flow_Test.list"

with open(saved_file_path_train, 'w') as f:
    for line in open('/data/ssy/code/LLM_MultiModal_VAD/data/UCF_RGB_Train.list', 'r').readlines():
        if line.strip()[-5] != '0':
            continue
        video_name = line.strip().split('/')[-1].split('_')[0]
        if video_name == "Normal":
            video_name = video_name + "_" + line.strip().split('/')[-1].split('_')[1]
        out = data_root + video_name + '_x264/feature.npy' + '\n'
        f.write(out)

with open(saved_file_path_test, 'w') as f:
    for line in open('/data/ssy/code/LLM_MultiModal_VAD/data/UCF_RGB_Test.list', 'r').readlines():
        if line.strip()[-5] != '0':
            continue
        video_name = line.strip().split('/')[-1].split('_')[0]
        if video_name == "Normal":
            video_name = video_name + "_" + line.strip().split('/')[-1].split('_')[1] + "_" + line.strip().split('/')[-1].split('_')[2]
        out = data_root + video_name + '_x264/feature.npy' + '\n'
        f.write(out)