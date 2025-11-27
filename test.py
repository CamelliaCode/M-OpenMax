from __future__ import print_function

import random

import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import pandas as pd
import torchvision
import numpy as np
import torchvision.transforms as transforms
# from get_dataset import *
# from data_p import *
from get_data import *
from torch.utils.data import TensorDataset, DataLoader
from evaluation import *
import argparse
import sys
sys.path.append("../..")
from openmax import compute_train_score_and_mavs_and_dists,fit_weibull,openmax
#from Modelbuilder import Network
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # CPU
    torch.cuda.manual_seed(seed) # GPU
    torch.cuda.manual_seed_all(seed) # All GPU
    os.environ['PYTHONHASHSEED'] = str(seed) # 禁止hash随机化
    torch.backends.cudnn.deterministic = True # 确保每次返回的卷积算法是确定的
    torch.backends.cudnn.benchmark = False # True的话会自动寻找最适合当前配置的高效算法，来达到优化运行效率的问题。False保证实验结果可复现

def evaluate(test_labels, predicted_labels):
    for index, value in enumerate(predicted_labels):
        if value >= 20:
            predicted_labels[index] = -1
    for index, value in enumerate(test_labels):
        if value >= 20:
            test_labels[index] = -1
    correct = (np.array(predicted_labels) == np.array(test_labels)).sum()
    acc = float(correct) / float(len(predicted_labels))

    # Micro-F-Measure
    tn = fp = tp = fn = 0
    for index in range(test_labels.shape[0]):
        if test_labels[index] == -1:
            if test_labels[index] == predicted_labels[index]:
                tn = tn + 1
            else:
                fp = fp + 1
        else:
            if test_labels[index] == predicted_labels[index]:
                tp = tp + 1
            else:
                fn = fn + 1
    prcn = tp / (tp + fp)
    rcll = tp / (tp + fn)
    f = 2 * ((prcn * rcll) / (prcn + rcll))

    # rejection
    for index, value in enumerate(predicted_labels):
        if value < 20 and value != -1:
            predicted_labels[index] = 1
    for index, value in enumerate(test_labels):
        if value < 20 and value != -1:
            test_labels[index] = 1
    rej = (np.array(predicted_labels) == np.array(test_labels)).sum()
    rej_acc = float(rej) / float(len(predicted_labels))
    return acc, prcn, rcll, f
def rejection(predict, label, train_class_num):
    """
    Returns the accuracy of EVT
    :return: float
    """
    assert len(predict) == len(label)
    for index, value in enumerate(predict):
        if value < train_class_num and value != -1:
            predict[index] = 1
    for index, value in enumerate(label):
        if value < train_class_num and value != -1:
            label[index] = 1
    correct = (np.array(predict) == np.array(label)).sum()
    return float(correct) / float(len(predict))

# def evol(labels, preds):
#     num_unknown_unknown = 0
#     num_known_unknown = 0
#     num_known_known = 0
#     num_unknown_known = 0
#     num_known_total = 12000
#     num_unknown_total = 15000
#     conf = np.zeros([20, 20])
#     for label, pred in zip(labels, preds):
#         if pred in range(20):
#             if label in range(20):
#                 num_known_known += 1
#                 conf[label, pred] += 1
#             else:
#                 num_unknown_known += 1
#         else:
#             if label in range(20):
#                 num_known_unknown +=1
#             else:
#                 num_unknown_unknown +=1
#     true_unknown = num_unknown_unknown / num_unknown_total
#     true_known = num_known_known / num_known_total
#     correct_predictions = np.trace(conf)
#     know_precision = correct_predictions / (num_known_known + num_unknown_known)
#     print('know_precision:{}'.format(know_precision))
#
#     print('true unknown rate:{}'.format(true_unknown))
#     print('true known rate:{}'.format(true_known))
def evol(labels, preds):
    num_unknown_unknown = 0
    num_known_unknown = 0
    num_known_known = 0
    num_unknown_known = 0
    num_known_total = 12000
    num_unknown_total = 3000
    conf = np.zeros([20, 20])
    conf1 = np.zeros([21, 21])
    for label, pred in zip(labels, preds):
        if pred in range(20):
            if label in range(20):
                num_known_known += 1
                conf[label, pred] += 1
                conf1[label, pred] += 1
            else:
                num_unknown_known += 1
                conf1[20, pred] += 1
        else:
            if label in range(20):
                num_known_unknown +=1
                conf1[label, 20] += 1
            else:
                num_unknown_unknown +=1
                conf1[20, 20] += 1
    # conf1_normalized = conf1 / conf1.sum(axis=1, keepdims=True)
    # conf1_normalized = np.nan_to_num(conf1_normalized)  # ´¦Àí¿ÉÄÜ³öÏÖµÄNaN
    labels = [
        '16FSK', '16PSK', '2ASK', '2FSK', '8FSK', '8PSK', 'AM', 'BPSK', 'DBPSK',
        'DQPSK', 'FM', 'OFDM1024', 'OFDM256', 'OFDM512', 'OFDM64', 'OQPSK',
        'QAM1024', 'QAM16', 'QAM256', 'QAM64', 'unknown'
    ]
    # labels = list(range(20)) + ['Unknown']
    plt.figure(figsize=(12, 10), dpi=300)
    sns.heatmap(conf1.astype(int), annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar=False, annot_kws={"size": 14}
                )
    plt.yticks(fontsize=16)
    plt.xticks(rotation=45, ha='right', fontsize=16)

    # for tick in plt.gca().get_yticklabels():
    #     tick.set_fontsize(16)
    plt.xlabel('Predicted Label', fontsize=18, labelpad=20)
    plt.ylabel('True Label', fontsize=18, labelpad=20)
    # plt.ylabel('True Label')
    plt.tight_layout(pad=1.0)  # µ÷Õû±ß¾à£¬Ê¹Í¼Ïñ¸ü½ô´Õ
    plt.savefig('confusion_matrix_narrow.pdf', bbox_inches='tight', pad_inches=0.1)
    plt.show()
    accr = (num_known_known + num_unknown_unknown) / (num_known_known + num_known_unknown +
                                                      num_unknown_known + num_unknown_unknown)
    true_unknown = num_unknown_unknown / num_unknown_total
    true_known = num_known_known / num_known_total
    correct_predictions = np.trace(conf)
    know_precision = correct_predictions / (num_known_known + num_unknown_known)
    print('know_precision:{}'.format(know_precision))
    print('accr:{}'.format(accr))

    print('true unknown rate:{}'.format(true_unknown))
    print('true known rate:{}'.format(true_known))
def t_test(net, exampleloader, testloader):
    net.eval()
    scores, labels = [], []
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.cuda(), targets.long().cuda()
            _, outputs = net(inputs)
            scores.append(outputs)
            labels.append(targets)

    # Get the prdict results.
    scores = torch.cat(scores,dim=0).cpu().numpy()
    labels = torch.cat(labels,dim=0).cpu().numpy()
    scores = np.array(scores)[:, np.newaxis, :]
    labels = np.array(labels)

    # Fit the weibull distribution from training data.
    print("Fittting Weibull distribution...")
    _, mavs, dists = compute_train_score_and_mavs_and_dists(args.train_class_num, exampleloader, net)
    categories = list(range(0, args.train_class_num))
    weibull_model = fit_weibull(mavs, dists, categories, args.weibull_tail, "euclidean")

    pred_softmax, pred_softmax_threshold, pred_openmax = [], [], []
    score_softmax, score_openmax = [], []
    for score in scores:
        so, ss = openmax(weibull_model, categories, score,
                         0.5, args.weibull_alpha, "euclidean")  # openmax_prob, softmax_prob
        pred_softmax.append(np.argmax(ss))
        pred_softmax_threshold.append(np.argmax(ss) if np.max(ss) >= args.weibull_threshold else args.train_class_num)
        pred_openmax.append(np.argmax(so) if np.max(so) >= args.weibull_threshold else args.train_class_num)
        # pred_openmax.append(np.argmax(so))
        score_softmax.append(ss)
        score_openmax.append(so)
        if np.nan in so:
            print(so)
    score_softmax = np.array(score_softmax)
    score_openmax = np.array(score_openmax)
    target_real = np.array(labels)
    softmax_threshold_target_pred = np.array(pred_softmax_threshold)
    # evol(target_real, softmax_threshold_target_pred)
    openmax_target_pred = np.array(pred_openmax)
    evol(target_real, openmax_target_pred)
    acc1, prcn, rcll, f1 = evaluate(target_real, openmax_target_pred)
    print('acc:{}'.format(acc1))
    print('prcn:{}'.format(prcn))
    print('rcll:{}'.format(rcll))
    print('f:{}'.format(f1))


    # 将预测标签存下来
    data_Y_pred = pd.DataFrame(softmax_threshold_target_pred)
    writer = pd.ExcelWriter("Results/softmax_threshold_pred_label.xlsx")
    data_Y_pred.to_excel(writer, 'page_1', float_format='%.5f')
    writer.save()
    writer.close()

    # 将预测标签存下来
    data_Y_pred = pd.DataFrame(openmax_target_pred)
    writer = pd.ExcelWriter("Results/openmax_pred_label.xlsx")
    data_Y_pred.to_excel(writer, 'page_1', float_format='%.5f')
    writer.save()
    writer.close()

    # 将原始标签存下来
    data_Y_real = pd.DataFrame(target_real)
    writer = pd.ExcelWriter("Results/label.xlsx")
    data_Y_real.to_excel(writer, 'page_1', float_format='%.5f')
    writer.save()
    writer.close()

    print("Evaluation...")
    eval_softmax = Evaluation(pred_softmax, labels, args.train_class_num, score_softmax)
    eval_softmax_threshold = Evaluation(pred_softmax_threshold, labels, args.train_class_num, score_softmax)
    eval_openmax = Evaluation(pred_openmax, labels, args.train_class_num, score_openmax)

    rejection_softmax = rejection(pred_softmax, labels, args.train_class_num)
    rejection_softmax_threshold = rejection(pred_softmax_threshold, labels, args.train_class_num)
    rejection_openmax = rejection(pred_openmax, labels, args.train_class_num)

    print(f"Softmax accuracy is %.8f" % (eval_softmax.accuracy))
    print(f"Softmax micro f measure is %.3f" % (eval_softmax.micro_f_measure))
    print(f"Softmax F1 is %.3f" % (eval_softmax.f1_measure))
    print(f"Softmax f1_macro is %.3f" % (eval_softmax.f1_macro))
    print(f"Softmax f1_macro_weighted is %.3f" % (eval_softmax.f1_macro_weighted))
    # print(f"Softmax area_under_roc is %.3f" % (eval_softmax.area_under_roc))
    print(f"Softmax accuracy_rejection is %.3f" % (rejection_softmax))
    print(f"_________________________________________")

    print(f"SoftmaxThreshold accuracy is %.8f" % (eval_softmax_threshold.accuracy))
    print(f"SoftmaxThreshold micro f measure is %.3f" % (eval_softmax_threshold.micro_f_measure))
    print(f"SoftmaxThreshold F1 is %.3f" % (eval_softmax_threshold.f1_measure))
    print(f"SoftmaxThreshold f1_macro is %.3f" % (eval_softmax_threshold.f1_macro))
    print(f"SoftmaxThreshold f1_macro_weighted is %.3f" % (eval_softmax_threshold.f1_macro_weighted))
    # print(f"SoftmaxThreshold area_under_roc is %.3f" % (eval_softmax_threshold.area_under_roc))
    print(f"SoftmaxThreshold accuracy_rejection is %.3f" % (rejection_softmax_threshold))
    print(f"_________________________________________")

    print(f"OpenMax accuracy is %.8f" % (eval_openmax.accuracy))
    print(f"OpenMax micro f measure is %.3f" % (eval_openmax.micro_f_measure))
    print(f"OpenMax F1 is %.3f" % (eval_openmax.f1_measure))
    print(f"OpenMax f1_macro is %.3f" % (eval_openmax.f1_macro))
    print(f"OpenMax f1_macro_weighted is %.3f" % (eval_openmax.f1_macro_weighted))
    # print(f"OpenMax area_under_roc is %.3f" % (eval_openmax.area_under_roc))
    print(f"OpenMax accuracy_rejection is %.3f" % (rejection_openmax))
    print(f"_________________________________________")

def Data_prepared():
    X_train, X_val, value_Y_train, value_Y_val = data_train()

    min_value = X_train.min()
    min_in_val = X_val.min()
    if min_in_val < min_value:
        min_value = min_in_val

    max_value = X_train.max()
    max_in_val = X_val.max()
    if max_in_val > max_value:
        max_value = max_in_val

    return max_value, min_value

def TrainDataset_prepared():
    X_train, X_val, value_Y_train, value_Y_val = data_train()

    max_value, min_value = Data_prepared()

    X_train = (X_train - min_value) / (max_value - min_value)
    X_val = (X_val - min_value) / (max_value - min_value)

    # X_train = X_train.transpose(0, 2, 1)
    # X_val = X_val.transpose(0, 2, 1)

    return X_train, X_val, value_Y_train, value_Y_val

def TestDataset_prepared():
    X_test, value_Y_test = data_test()
    max_value, min_value = Data_prepared()
    X_test = (X_test - min_value) / (max_value - min_value)
    # X_test = X_test.transpose(0, 2, 1)

    return X_test, value_Y_test
def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
    parser.add_argument('--lr', default=0.001, type=float, help='learning rate')
    parser.add_argument('--resume', default='', type=str, metavar='PATH', help='path to latest checkpoint (default: none)')
    parser.add_argument('--bs', default=128, type=int, help='batch size')
    parser.add_argument('--es', default=200, type=int, help='epoch size')
    parser.add_argument('--train_class_num', default=20, type=int, help='Classes used in training')
    parser.add_argument('--test_class_num', default=25, type=int, help='Classes used in testing')
    parser.add_argument('--includes_all_train_class', default=True,  action='store_true',help='If required all known classes included in testing')
    parser.add_argument('--evaluate', action='store_true',help='Evaluate without training')
    parser.add_argument('--seed', type=int, default=1234,help='Random seed (default: 1234)')

    #Parameters for weibull distribution fitting.
    parser.add_argument('--weibull_tail', default=20, type=int, help='Classes used in testing')
    parser.add_argument('--weibull_alpha', default=3, type=int, help='Classes used in testing')
    parser.add_argument('--weibull_threshold', default=0.9, type=float, help='Classes used in testing')

    args = parser.parse_args()
    return args

def main():
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)

    # Data
    print('==> Preparing data..')

    X_train, X_val, Y_train, Y_val = TrainDataset_prepared()
    X_test, Y_test = TestDataset_prepared()

    train_dataset = TensorDataset(torch.Tensor(X_train), torch.Tensor(Y_train))
    test_dataset = TensorDataset(torch.Tensor(X_test), torch.Tensor(Y_test))

    exampleloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=args.bs, shuffle=False)
    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=args.bs, shuffle=True)

    net_test = torch.load('model/net_classes20_0.05-2.pth')
    print(net_test)
    t_test(net_test, exampleloader, testloader)

if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    main()