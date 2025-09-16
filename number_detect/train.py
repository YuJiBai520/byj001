from tkinter import image_names
import cv2
import numpy as np
from numpy.random import logistic
from openai import models
from scipy.ndimage import label
import csv
from sklearn.linear_model import LogisticRegression
import joblib
train_path ="mnist_train.csv"#训练数据集表格
data=[]#用来存放训练数据
labels=[]#存放标签数据
img_dir = "./mnist_jpg/"
model_save_path = "./mnist_model.pkl" # 保存模型的路径
# 根据训练数据的 CSV 表格路径读取图像和标签
if __name__ == "__main__":
    with open(train_path,"r") as f:  # 打开 CSV 文件
        for line in f.readlines():
            img_name,label = line.replace("\n","").split(",")
            img_path = img_dir + img_name
            print(img_name)
            img = cv2.imread(img_path)#读取图像
            img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)#转为灰度图
            img=img.flatten()#将二维图像转换为一维数组
            data.append(img)#将图像数据添加到图像列表
            labels.append(int(label))#将标签转换为整数并添加到标签列表
        data= np.array(data)  # 将数据转换为 NumPy 数组
        labels = np.array(labels)  # 将标签转换为 NumPy 数组
        # 训练模型并保存
        model = LogisticRegression(max_iter=1000)# 创建逻辑回归模型
        model.fit(data,labels)  # 训练模型
        joblib.dump(model,model_save_path) # 保存模型到指定路径
        # 进行预测，并打印预测结果和准确率
        predict = model.predict(data) # 进行预测
        print("模型已保存到",model_save_path)   # 打印预测结果
        print(" 训练集准确率：",sum(predict == labels)/len(data)*100,"%") # 打印准确率

