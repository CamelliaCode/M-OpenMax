from __future__ import print_function

import random

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from centerLoss import CenterLoss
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
# from Modelbuilder import Network
from model import ConvNet
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # CPU
    torch.cuda.manual_seed(seed) # GPU
    torch.cuda.manual_seed_all(seed) # All GPU
    os.environ['PYTHONHASHSEED'] = str(seed) # 禁止hash随机化
    torch.backends.cudnn.deterministic = True # 确保每次返回的卷积算法是确定的
    torch.backends.cudnn.benchmark = False # True的话会自动寻找最适合当前配置的高效算法，来达到优化运行效率的问题。False保证实验结果可复现

# Training
def train(net,trainloader,optimizer,optimizer_cent,criterion,criterion_cent,lc):
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.cuda(), targets.long().cuda()
        optimizer.zero_grad()
        optimizer_cent.zero_grad()
        feature, outputs = net(inputs)
        loss1 = criterion(outputs, targets)
        loss2 = criterion_cent(feature, targets)
        loss = loss1 + lc * loss2
        loss.backward()
        optimizer.step()
        optimizer_cent.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    print('Train \tClassifier_Loss: {:.6f}, Accuracy: {}/{} ({:0f}%)\n'.format(
        train_loss/(batch_idx+1),
        correct,
        total,
        100.*correct/total))

def evaluation(net, valloader, criterion,criterion_cent,lc):
    net.eval()
    eval_loss = total = correct = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(valloader):
            inputs, targets = inputs.cuda(), targets.long().cuda()
            feature, outputs = net(inputs)
            loss1 = criterion(outputs, targets)
            loss2 = criterion_cent(feature, targets)
            loss = loss1 + lc * loss2
            eval_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    print('Validation \tClassifier_Loss: {:.6f}, Accuracy: {}/{} ({:0f}%)\n'.format(
        eval_loss/(batch_idx+1),
        correct,
        total,
        100.*correct/total))

    return eval_loss/(batch_idx+1)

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
        so, ss = openmax(weibull_model, categories, score, 0.5, args.weibull_alpha, "euclidean")  # openmax_prob, softmax_prob
        pred_softmax.append(np.argmax(ss))
        pred_softmax_threshold.append(np.argmax(ss) if np.max(ss) >= args.weibull_threshold else args.train_class_num)
        pred_openmax.append(np.argmax(so) if np.max(so) >= args.weibull_threshold else args.train_class_num)
        score_softmax.append(ss)
        score_openmax.append(so)

    print("Evaluation...")
    eval_softmax = Evaluation(pred_softmax, labels, args.train_class_num, score_softmax)
    eval_softmax_threshold = Evaluation(pred_softmax_threshold, labels, args.train_class_num, score_softmax)
    eval_openmax = Evaluation(pred_openmax, labels, args.train_class_num, score_openmax)

    print(f"Softmax accuracy is %.3f" % (eval_softmax.accuracy))
    print(f"Softmax micro f measure is %.3f" % (eval_softmax.micro_f_measure))
    print(f"Softmax F1 is %.3f" % (eval_softmax.f1_measure))
    print(f"Softmax f1_macro is %.3f" % (eval_softmax.f1_macro))
    print(f"Softmax f1_macro_weighted is %.3f" % (eval_softmax.f1_macro_weighted))
    print(f"_________________________________________")

    print(f"SoftmaxThreshold accuracy is %.3f" % (eval_softmax_threshold.accuracy))
    print(f"SoftmaxThreshold micro f measure is %.3f" % (eval_softmax_threshold.micro_f_measure))
    print(f"SoftmaxThreshold F1 is %.3f" % (eval_softmax_threshold.f1_measure))
    print(f"SoftmaxThreshold f1_macro is %.3f" % (eval_softmax_threshold.f1_macro))
    print(f"SoftmaxThreshold f1_macro_weighted is %.3f" % (eval_softmax_threshold.f1_macro_weighted))
    print(f"_________________________________________")

    print(f"OpenMax accuracy is %.3f" % (eval_openmax.accuracy))
    print(f"OpenMax micro f measure is %.3f" % (eval_openmax.micro_f_measure))
    print(f"OpenMax F1 is %.3f" % (eval_openmax.f1_measure))
    print(f"OpenMax f1_macro is %.3f" % (eval_openmax.f1_macro))
    print(f"OpenMax f1_macro_weighted is %.3f" % (eval_openmax.f1_macro_weighted))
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
    X_test, Y_test = data_test()

    max_value, min_value = Data_prepared()

    X_test = (X_test - min_value) / (max_value - min_value)
    # X_test = X_test.transpose(0, 2, 1)

    return X_test, Y_test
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
    # torch.manual_seed(args.seed)

    start_epoch = 0  # start from epoch 0 or last checkpoint epoch

    # Data
    print('==> Preparing data..')

    X_train, X_val, Y_train, Y_val = TrainDataset_prepared()
    X_test, Y_test = TestDataset_prepared()

    train_dataset = TensorDataset(torch.Tensor(X_train), torch.Tensor(Y_train))
    val_dataset = TensorDataset(torch.Tensor(X_val), torch.Tensor(Y_val))
    test_dataset = TensorDataset(torch.Tensor(X_test), torch.Tensor(Y_test))

    trainloader = torch.utils.data.DataLoader(dataset=train_dataset,batch_size=args.bs,shuffle=True)
    exampleloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=args.bs, shuffle=False)
    valloader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=args.bs, shuffle=True)
    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=args.bs, shuffle=True)

    # Model
    print('==> Building model..')
    net = ConvNet(num_classes=args.train_class_num, feature_dim=128)
    net = net.cuda()
    print(net)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    lc = 0.05
    criterion_cent = CenterLoss(num_classes=20, feat_dim=128, use_gpu=torch.cuda.is_available())
    optimizer_cent = optim.Adam(criterion_cent.parameters(), lr=0.001)
    if not args.evaluate:
        current_loss_value = 100
        for epoch in range(start_epoch, args.es):
            print('\nEpoch: %d' % (epoch+1))
            train(net, trainloader, optimizer, optimizer_cent, criterion, criterion_cent, lc)
            eval_loss = evaluation(net, valloader, criterion,criterion_cent,lc)
            if current_loss_value > eval_loss:
                torch.save(net, 'model/net_classes20_0.05-2.pth')
                print('save')
                current_loss_value = eval_loss
            # don't test the first epoch, cause some classes may have no predict samples, leading to error caused by
            # compute_train_score_and_mavs_and_dists
            if epoch % 5 == 0 and epoch != 0:
               net_test = torch.load('model/net_classes20_0.05-2.pth')
               t_test(net_test, exampleloader, testloader)

        net_test = torch.load('model/net_classes20_0.05-2.pth')
        t_test(net_test, exampleloader, testloader)

if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    main()