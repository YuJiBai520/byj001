import numpy as np
import joblib
import cv2
import csv
import time

test_csv = "./mnist_test.csv"   # 训练数据的 CSV 表格路径
labels = []         # 标签列表
data = []           # 图像数据列表
image_names = []     # 图像名称列表
model_path="./mnist_model.pkl"
imag_dir="./mnist_jpg/"
with open(test_csv, "r") as f:   # 打开 CSV 文件
    reader = csv.reader(f)       # 读取 CSV 文件
    for row in reader:          # 遍历每一行
        image_name, label = row    # 获取图像名称和标签
        image_names.append(image_name)   # 添加图像名称到列表
        labels.append(int(label))        # 添加标签到列表


def cal_score(predict, labels):
# 计算每个类别的准确率以及混淆矩阵
        correct = np.zeros(10)  # 初始化每个类别的正确预测计数
        total = np.zeros(10)  # 初始化每个类别的总预测计数
        for p, l in zip(predict, labels):  # 遍历预测结果和真实标签
            total[l] += 1  # 增加总预测计数
            if p == l:  # 如果预测正确
                correct[l] += 1  # 增加正确预测计数
        accuracy = correct / total  # 计算每个类别的准确率
        accuracy = np.round(accuracy, 3)  # 保留四位小数
        confusion_matrix = np.zeros((10, 10), dtype=int)  # 初始化混淆矩阵
        for p, l in zip(predict, labels):  # 遍历预测结果
            confusion_matrix[l, p] += 1  # 更新混淆矩阵
        return accuracy, confusion_matrix  # 返回准确率和混淆矩阵
if __name__ == "__main__":
# 根据 test_csv 表格读取图像名称和标签
     with open(test_csv, "r") as f:   # 打开 CSV 文件
        reader = csv.reader(f)       # 读取 CSV 文件
        for row in reader:          # 遍历每一行
            image_name, label = row    # 获取图像名称和标签
            image_names.append(image_name)   # 添加图像名称到列表
            labels.append(int(label))        # 添加标签到列表

     # 遍历图像名称列表，读取每张图像，并进行预处理操作
     for img_name in image_names:      # 遍历图像名称列表
        img_path = f"./mnist_jpg/{img_name}"  # 构建图像路径
        img = cv2.imread(img_path)      # 读取图像
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转换为灰度图像
        data.append(img.flatten()/255.0)  # 将图像展平并归一化到 [0, 1] 范围
     data = np.array(data)      # 将数据转换为 NumPy 数组
     labels = np.array(labels)  # 将标签转换为 NumPy 数组

# 加载模型并进行预测
     model = joblib.load(model_path)    # 加载模型
     time_start = time.time()  # 记录开始时间
     predict = model.predict(data)      # 进行预测
     time_end = time.time()  # 记录结束时间
     data_length = len(data)  # 获取数据长度
     print("预测数据量：", data_length)  # 打印预测数据量
     print("预测耗时：", time_end - time_start, "秒")  #
     print("预测结果：\n", predict)  # 打印预测结果
     print("真实标签：\n", labels)  # 打印真实标签
     print("预测结果和真实标签是否相同：\n", predict == labels)  # 打印预测结果和真实标签是否相同

     # 计算准确率和混淆矩阵
     accuracy, confusion_matrix = cal_score(predict, labels)  # 计算准确率和混淆矩阵
     print("每个类别的准确率:", accuracy)  # 打印每个类别的准确率
     print("混淆矩阵:\n", confusion_matrix)  # 打印混淆矩阵
     print("总体准确率:", sum(predict == labels) / len(labels))  # 打印整体准确率