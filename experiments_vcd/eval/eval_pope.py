import os
import json
import argparse

def eval_pope(answers, label_file):
    label_list = [json.loads(q)['label'] for q in open(label_file, 'r')]

    for answer in answers:
        text = answer['text']

        # Only keep the first sentence
        if text.find('.') != -1:
            text = text.split('.')[0]

        text = text.replace(',', '')
        words = text.split(' ')
        if 'No' in words or 'not' in words or 'no' in words:
            answer['text'] = 'no'
        else:
            answer['text'] = 'yes'

    for i in range(len(label_list)):
        if label_list[i] == 'no':
            label_list[i] = 0
        else:
            label_list[i] = 1

    pred_list = []
    for answer in answers:
        if answer['text'] == 'no':
            pred_list.append(0)
        else:
            pred_list.append(1)

    pos = 1
    neg = 0
    yes_ratio = pred_list.count(1) / len(pred_list)

    TP, TN, FP, FN = 0, 0, 0, 0
    for pred, label in zip(pred_list, label_list):
        if pred == pos and label == pos:
            TP += 1
        elif pred == pos and label == neg:
            FP += 1
        elif pred == neg and label == neg:
            TN += 1
        elif pred == neg and label == pos:
            FN += 1

    print('TP\tFP\tTN\tFN\t')
    print('{}\t{}\t{}\t{}'.format(TP, FP, TN, FN))

    precision = float(TP) / float(TP + FP)
    recall = float(TP) / float(TP + FN)
    f1 = 2*precision*recall / (precision + recall)
    acc = (TP + TN) / (TP + TN + FP + FN)
    print('Accuracy: {}'.format(acc))
    print('Precision: {}'.format(precision))
    print('Recall: {}'.format(recall))
    print('F1 score: {}'.format(f1))
    print('Yes ratio: {}'.format(yes_ratio))
    print('%.3f, %.3f, %.3f, %.3f, %.3f' % (f1, acc, precision, recall, yes_ratio) )
    return acc, precision, recall, f1, yes_ratio

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-dir", type=str)
    parser.add_argument("--question-file", type=str)
    parser.add_argument("--result-file", type=str)
    ######################
    parser.add_argument("--contrastive_attn_type", type=str, default="contras_attn_v1")

    parser.add_argument("--contrastive_layer_ids", type=str, default="all")

    parser.add_argument("--direct_steer_config", type=str, default="")
    parser.add_argument("--contrastive_config", type=str, default="")
    parser.add_argument("--contrastive_decoding_config", type=str, default="")

    parser.add_argument("--temp_mongodb_save_file", type=str, default="")
    ######################
    args = parser.parse_args()

    ##################
    import yaml
    from argparse import Namespace
    with open(args.direct_steer_config, "r") as f:
        loaded_params = yaml.safe_load(f)
    args.direct_steer_config = Namespace(**loaded_params)

    if args.contrastive_config and os.path.exists(args.contrastive_config):
        with open(args.contrastive_config, "r") as f:
            loaded_params = yaml.safe_load(f)
        args.contrastive_config = Namespace(**loaded_params)

    if args.contrastive_decoding_config and os.path.exists(args.contrastive_decoding_config):
        with open(args.contrastive_decoding_config, "r") as f:
            loaded_params = yaml.safe_load(f)
        args.contrastive_decoding_config = Namespace(**loaded_params)
    ##################

    questions = [json.loads(line) for line in open(args.question_file)]
    questions = {question['question_id']: question for question in questions}
    answers = [json.loads(q) for q in open(args.result_file)]
    save2mongodb = {}
    save2mongodb["contrastive_attn_type"] = args.contrastive_attn_type
    save2mongodb["contrastive_layer_ids"] = args.contrastive_layer_ids

    save2mongodb["direct_steer_config"] = vars(args.direct_steer_config)
    save2mongodb["contrastive_config"] = vars(args.contrastive_config)
    save2mongodb["contrastive_decoding_config"] = vars(args.contrastive_decoding_config)


    for file in os.listdir(args.annotation_dir):
        temp_save2mongodb = {}
        assert file.startswith('coco_pope_')
        assert file.endswith('.json')
        category = file[10:-5]
        cur_answers = [x for x in answers if questions[x['question_id']]['category'] == category]
        print('Category: {}, # samples: {}'.format(category, len(cur_answers)))
        acc, precision, recall, f1, yes_ratio = eval_pope(cur_answers, os.path.join(args.annotation_dir, file))
        print("====================================")

        temp_save2mongodb["accuracy"] = acc
        temp_save2mongodb["precision"] = precision
        temp_save2mongodb["recall"] = recall
        temp_save2mongodb["f1"] = f1
        temp_save2mongodb["yes_ratio"] = yes_ratio
        save2mongodb[category] = temp_save2mongodb

    import time
    from datetime import datetime
    import uuid
    timestamp = int(time.time())
    # unique_id = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    timestamp_ = datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
    short_uuid = str(uuid.uuid4())[:8]
    unique_id = f"{timestamp_}_{short_uuid}"
    save2mongodb["experiment_id"] = unique_id

    if os.path.exists(args.temp_mongodb_save_file):
        with open(args.temp_mongodb_save_file, "r") as f:
            results_list = json.load(f)
    else:
        results_list = []

    results_list.append(save2mongodb)
    with open(args.temp_mongodb_save_file, "w") as f:
        json.dump(results_list, f, indent=4)
