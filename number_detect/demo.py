import gradio as gr
import cv2
import joblib

model_path = "./mnist_model.pkl"
model = joblib.load(model_path)  # 加载模型

def inference(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # 转为灰度图
    img = img.flatten()/ 255.0  # 展评并归一化
    img = img.reshape(1, -1)  # 将输入数据调整为二维矩阵
    prediction = model.predict(img)  # 进行预测
    return str(prediction[0])
# 创建 Gradio 接口
demo = gr.Interface(fn=inference, inputs="image", outputs="label")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=8039, share=True)