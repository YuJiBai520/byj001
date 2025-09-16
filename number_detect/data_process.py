import  os      #操作文件
import random   #随机库
import csv      #表格库
from tkinter import image_names

image_dir="./mnist_jpg"
ratio=0.8
train_path = "./mnist_train.csv"#训练集的csv表格
test_path = "./mnist_test.csv"#测试集的csv表格
if __name__=="__main__":
    #数据集划分
    image_names = os.listdir(image_dir)#获取所有目录下所有图片的文件名
    random.shuffle(image_names)  # 打乱图片顺序
    train_number = int(ratio * (len(image_names)))  # 计算训练集数量
    train_data = image_names[:train_number]  # 测试集数据
    test_data = image_names[train_number:]  # 训练集数据
    # 将训练集和测试集的数据和标签写入CSV表格中
    with open(train_path, "w", newline='', encoding='utf-8') as f:   # 打开训练集CSV文件
        writer = csv.writer(f)             # 创建CSV写入器
        for image_name in train_data:      # 遍历训练集数据
             label = image_name[-5]         # 获取标签（假设标签在文件名的倒数第5个字符）
             writer.writerow([image_name, label])   # 写入一行数据到CSV文件中
    with open(test_path, "w", newline='', encoding='utf-8') as f:  # 打开测试集CSV文件
        writer = csv.writer(f)  # 创建CSV写入器
        for image_name in test_data:  # 遍历测试集数据
            label = image_name[-5]  # 获取标签（假设标签在文件名的倒数第5个字符）
            writer.writerow([image_name, label])  # 写入一行数据到CSV文件中