import pandas as pd
import torch
import torch.utils.data as Data
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.model_selection import KFold
from stackbitrans import *
from rnn_transformer import *
from gru_transformer import *
import numpy as np
import torch.nn.functional as F
import math
from data_process import *
import collections
from model import *
import warnings
warnings.filterwarnings("ignore")

def calc(TN, FP, FN, TP):
    SN = TP / (TP + FN)  # recall
    SP = TN / (TN + FP)
    # Precision = TP / (TP + FP)
    ACC = (TP + TN) / (TP + TN + FN + FP)
    # F1 = (2 * TP) / (2 * TP + FP + FN)
    fz = TP * TN - FP * FN
    fm = (TP + FN) * (TP + FP) * (TN + FP) * (TN + FN)
    MCC = fz / pow(fm, 0.5)
    return SN, SP, ACC, MCC

def train_model(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids, labels = batch
        input_ids, labels = input_ids.to(device),  labels.to(device)

        optimizer.zero_grad()
        outputs = model(input_ids)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(train_loader)

# 评估函数
def evaluate_model(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    y_pred = []
    y_true = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids, labels = batch
            input_ids, labels = input_ids.to(device), labels.to(device)

            outputs = model(input_ids)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            pred = outputs.argmax(dim=1)
            correct += (pred == labels).sum().item()
            y_pred.extend(pred.cpu().numpy())
            y_true.extend(labels.cpu().numpy())
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
    sn, sp, acc, mcc = calc(tn, fp, fn, tp)
    Precision = metrics.precision_score(y_true, y_pred)
    Recall = metrics.recall_score(y_true, y_pred)
    F1 = metrics.f1_score(y_true, y_pred)
    accuracy = correct / len(test_loader.dataset)
    return total_loss / len(test_loader), accuracy,sn, sp, acc, mcc, Precision, F1


history = collections.defaultdict(list) # 记录每一折的各种指标
X_train, y_train = load_data_from_txt('../BaiShao.txt')
X_train = np.array(X_train)
y_train = np.array(y_train)
kfold = KFold(n_splits=10, shuffle=True, random_state=42)
for fold, (train_idx, valid_idx) in enumerate(kfold.split(X_train)):
    print(type(train_idx), train_idx.shape)
    print(f'Fold {fold + 1}')
    trainX, trainy = X_train[train_idx], y_train[train_idx]
    testX, testy = X_train[valid_idx], y_train[valid_idx]
    dataset_train = MyDataSet(trainX, trainy)
    dataset_test = MyDataSet(testX, testy)

    train_loader = Data.DataLoader(dataset_train, batch_size=64, shuffle=True)
    test_loader = Data.DataLoader(dataset_test, batch_size=64, shuffle=False)
    vocab_size = len(protein_residue2idx)
    d_model = 256
    d_ff = 512
    n_layers = 4
    n_heads = 4
    max_len = 51

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PTMWithLSTMAttention(vocab_size, d_model, d_ff, n_layers, n_heads, max_len).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.00001)

    loss = []
    n_epochs = 1000
    best_accuracy = 0.0
    best_model_path = "best_model.pth"
    epoch_list = []
    acc_list = []
    for epoch in range(n_epochs):
        train_loss = train_model(model, train_loader, criterion, optimizer, device)
        loss.append(train_loss)
        test_loss, test_accuracy, sn, sp, acc, mcc, Precision, F1 = evaluate_model(model, test_loader, criterion,
                                                                                   device)
        epoch_list.append(epoch + 1)
        acc_list.append(test_accuracy)
        print(
            f'Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, sn:{sn:.4f}, sp:{sp:.4f}, mcc:{mcc:.4f}, Precision:{Precision:.4f}, F1:{F1:.4f}')
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            bsn = sn
            bsp = sp
            bmcc = mcc
            bF1 = F1
            torch.save(model.state_dict(), best_model_path)
            print(f'新最佳模型保存于 Epoch {epoch + 1}，准确度: {best_accuracy:.4f}')

    print(f'训练完成。最高准确度: {best_accuracy:.4f}，模型已保存到 {best_model_path}，sn:{bsn:.4f}, sp:{bsp:.4f}, mcc:{bmcc:.4f}, F1:{bF1:.4f}')
    history['Acc'].append("{:.4f}".format(best_accuracy))
    history['sn'].append("{:.4f}".format(bsn))
    history['sp'].append("{:.4f}".format(bsp))
    history['mcc'].append("{:.4f}".format(bmcc))
    history['F1'].append("{:.4f}".format(bF1))
print(history)
df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in history.items()]))
# 将 DataFrame 写入 CSV 文件
df.to_csv('history.csv', index=False)
print("Data written to history.csv successfully.")
print('ACC:',np.mean(history['Acc']))
print('sn:',np.mean(history['sn']))
print('sp:',np.mean(history['sp']))
print('mcc:',np.mean(history['mcc']))
print('F1:',np.mean(history['F1']))