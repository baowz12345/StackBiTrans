import pandas as pd
import torch
import torch.utils.data as Data
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import metrics
from stackbitrans import *
import numpy as np
import torch.nn.functional as F
import math
from data_process import *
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



train_sequences, train_labels = load_data_from_txt('../BaiShao.txt')
print(train_labels)
X_train, X_test, y_train, y_test = train_test_split(train_sequences,train_labels, test_size=0.33, random_state=42)
print(pd.value_counts(y_test))

dataset_train = MyDataSet(X_train, y_train)
dataset_test = MyDataSet(X_test, y_test)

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
optimizer = optim.AdamW(model.parameters(), lr=0.0001)

loss = []
n_epochs = 500
best_accuracy = 0.0
best_model_path = "best_model.pth"
epoch_list = []
acc_list = []
for epoch in range(n_epochs):
    train_loss = train_model(model, train_loader, criterion, optimizer, device)
    loss.append(train_loss)
    test_loss, test_accuracy, sn, sp, acc, mcc, Precision, F1= evaluate_model(model, test_loader, criterion, device)
    epoch_list.append(epoch + 1)
    acc_list.append(test_accuracy)
    print(f'Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, sn:{sn:.4f}, sp:{sp:.4f}, mcc:{mcc:.4f}, Precision:{Precision:.4f}, F1:{F1:.4f}')
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        bsn = sn
        bsp = sp
        bmcc = mcc
        bF1 = F1
        torch.save(model.state_dict(), best_model_path)
        print(f'新最佳模型保存于 Epoch {epoch+1}，准确度: {best_accuracy:.4f}')

print(f'训练完成。最高准确度: {best_accuracy:.4f}，模型已保存到 {best_model_path}，sn:{bsn:.4f}, sp:{bsp:.4f}, mcc:{bmcc:.4f}, F1:{bF1:.4f}')
# Create two separate plots
plt.figure(figsize=(10, 6))

# Plot 1: Sine wave
plt.subplot(2, 1, 1)  # (rows, columns, panel number)
plt.plot(epoch_list, loss, label="loss", linewidth=2)
plt.title("loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.grid(True)

# Plot 2: Cosine wave
plt.subplot(2, 1, 2)
plt.plot(epoch_list, acc_list, label="acc", color="orange", linewidth=2)
plt.title("acc")
plt.xlabel("epoch")
plt.ylabel("acc")
plt.legend()
plt.grid(True)

# Adjust layout and display the plots
plt.tight_layout()
plt.show()