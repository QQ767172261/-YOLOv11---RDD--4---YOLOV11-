如何调用官方YOLOv11模型训练EDD道路裂缝检测数据集 4类别通过训练出的权重建立深度学习YOLOV11道路裂缝病害检测系统
@[toc]
以下文字及代码仅供参考。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ed4cf326005643268ab96dcdbcb2aaf5.png)


RDD2022，道路瑕疵数据集，一共两万多张图片，已经标注好，txt格式，已经划分好训练集和验证集，可直接训练
图片2万张左右，200个epoch训练精度60左右。图片是清洗过的，去掉了repair类别，训练集:验证集是7:3。一共四类D00纵向裂缝 D10横向裂缝 D20网状裂缝 D40坑洞。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/447f445689af437d9bfab5d5cecc1e8f.png)
# 基于 YOLOv11 的道路瑕疵检测系统构建指南（RDD2022 数据集）

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b5ca5183554a4136ae2a2bbaaa12897a.png)

## 🧰 环境搭建

### 1. 安装 CUDA 驱动
确保你的 GPU 支持 CUDA。使用以下命令查看当前驱动版本：

```bash
nvidia-smi
```

如果未安装，前往 [NVIDIA 官网](https://www.nvidia.com/Download/index.aspx) 下载并安装合适的驱动。

---

### 2. 安装 Anaconda

从官网下载并安装 [Anaconda](https://www.anaconda.com/products/distribution)

---

### 3. 创建 Python 虚拟环境

```bash
conda create --name yolov11_rdd python=3.9
conda activate yolov11_rdd
```

---

### 4. 安装依赖项

```bash
pip install torch torchvision torchaudio
pip install ultralytics==8.3.0   # 官方支持 YOLOv11 的最新版
pip install opencv-python
pip install numpy
pip install matplotlib
pip install tqdm
```

> ✅ **注意**：YOLOv11 是 Ultralytics 最新发布的模型，请确保 `ultralytics` 版本为 **8.3.0 或以上**

---

## 📁 数据集准备（RDD2022）

### 数据结构要求如下：

```
RDD2022/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1dd5566178654efc85b5b53653012aa4.png)

### `data.yaml` 内容如下：

```yaml
train: ./RDD2022/images/train
val: ./RDD2022/images/val

nc: 4
names: ['D00', 'D10', 'D20', 'D40']
```

---

## 🏋️‍♂️ 使用 YOLOv11 训练模型

### 加载官方预训练的 YOLOv11 模型

```python
from ultralytics import YOLO

# 加载官方预训练 YOLOv11 模型（例如：yolov11s.pt）
model = YOLO('yolov11s.pt')  # 可选：yolov11n.pt, yolov11s.pt, yolov11m.pt, yolov11l.pt, yolov11x.pt
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dca43cca3a1e4537a2939ab33f0abb21.png)

### 开始训练（推荐配置）

```python
results = model.train(
    data='path/to/data.yaml',
    epochs=200,
    imgsz=640,
    batch=16,
    name='rdd2022_yolov11s',
    pretrained=True,
    optimizer='AdamW',
    lr0=1e-3,
    lrf=1e-4,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    patience=10,
    device=0 if torch.cuda.is_available() else None,
    workers=4,
    project="runs/rdd2022",
)
```

---

### 验证模型性能

```python
metrics = model.val()
print("验证结果：", metrics.box.map)  # 输出 mAP@0.5
```

---

### 导出 ONNX 格式用于部署

```python
model.export(format='onnx')
```

---

## 🔍 推理代码

### 单张图片推理

```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/rdd2022/rdd2022_yolov11s/weights/best.pt')

# 图片路径
image_path = 'test_images/example.jpg'

# 进行预测
results = model(image_path)

# 绘制结果
for result in results:
    annotated_img = result.plot()
    cv2.imshow('Detection Result', annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

---

### 批量图片推理

```python
import os
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/rdd2022/rdd2022_yolov11s/weights/best.pt')

# 输入输出目录
input_dir = 'RDD2022/images/test'
output_dir = 'detection_results'

os.makedirs(output_dir, exist_ok=True)

# 批量处理
for img_file in os.listdir(input_dir):
    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(input_dir, img_file)
        results = model(image_path)
        for result in results:
            annotated_img = result.plot()
            output_path = os.path.join(output_dir, img_file)
            cv2.imwrite(output_path, annotated_img)

print(f"✅ 批量推理完成，结果已保存到 {output_dir}")
```

---

## 🖥️ 实时视频检测系统（Tkinter GUI 示例）

```python
import tkinter as tk
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO

class RealTimeCrackDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("道路瑕疵实时检测 - YOLOv11")

        self.model = YOLO('runs/rdd2022/rdd2022_yolov11s/weights/best.pt')
        self.cap = cv2.VideoCapture(0)

        self.panel = tk.Label(root)
        self.panel.pack()

        self.update_frame()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame)
            annotated_frame = results[0].plot()
            img = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            img = img.resize((640, 480))
            imgtk = ImageTk.PhotoImage(image=img)
            self.panel.imgtk = imgtk
            self.panel.configure(image=imgtk)
        self.root.after(10, self.update_frame)

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = RealTimeCrackDetector(root)
    root.mainloop()
```

---

基于YOLOv11（假设为Ultralytics YOLO系列最新模型）构建一个道路裂缝检测系统，包括裂缝识别计数和坑槽报警功能 按照以下步骤进行。使用Python和一些常用的库来实现这一目标。

### 环境准备

确保你已经完成了前面提到的环境搭建步骤，并且有训练好的YOLOv11模型权重文件（例如`best.pt`）。如果你还没有训练模型，请参考之前的指南。

### 代码实现

#### 导入必要的库

```python
from ultralytics import YOLO
import cv2
import numpy as np
```

#### 加载模型

```python
# 加载训练好的YOLOv11模型
model = YOLO('runs/rdd2022/rdd2022_yolov11s/weights/best.pt')
```

#### 定义裂缝识别计数与坑槽报警逻辑

这里我们将定义一个函数来处理图像或视频帧，进行预测，并根据预测结果执行裂缝识别计数和坑槽报警。

```python
def detect_cracks_and_alert(image):
    # 进行预测
    results = model.predict(image)
    
    crack_count = 0
    pothole_detected = False
    
    for result in results:
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            cls = int(box.cls[0])
            conf = box.conf[0]
            
            if conf > 0.5:  # 设置置信度阈值
                # 绘制边界框
                r = box.xyxy
                color = (0, 255, 0) if cls != 3 else (0, 0, 255)  # D40坑洞用红色表示
                cv2.rectangle(image, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), color, 2)
                
                # 添加标签
                label = f'{model.names[int(cls)]} {conf:.2f}'
                cv2.putText(image, label, (int(r[0]), int(r[1]) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                if cls == 3:  # 如果是D40坑洞
                    pothole_detected = True
                else:
                    crack_count += 1
    
    return image, crack_count, pothole_detected
```

#### 实时视频流检测系统

我们可以创建一个简单的GUI界面或者直接在控制台运行实时检测。

##### 控制台版本

```python
cap = cv2.VideoCapture(0)  # 或者使用视频文件路径替换0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    annotated_frame, count, alert = detect_cracks_and_alert(frame)
    
    # 显示检测结果
    cv2.imshow('Crack Detection', annotated_frame)
    
    # 坑洞报警
    if alert:
        print("警告：发现坑洞！")
    
    # 打印裂缝数量
    print(f"当前帧中检测到的裂缝数量: {count}")
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

##### GUI版本（使用Tkinter）

```python
import tkinter as tk
from PIL import Image, ImageTk

class CrackDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("道路裂缝检测系统")
        
        self.panel = tk.Label(root)
        self.panel.pack(pady=10)
        
        self.crack_count_label = tk.Label(root, text="裂缝数量: 0")
        self.crack_count_label.pack(pady=5)
        
        self.alert_label = tk.Label(root, text="", fg="red")
        self.alert_label.pack(pady=5)
        
        self.cap = cv2.VideoCapture(0)
        self.update_frame()
    
    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            annotated_frame, count, alert = detect_cracks_and_alert(frame)
            
            img = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            img = img.resize((640, 480))
            imgtk = ImageTk.PhotoImage(image=img)
            self.panel.imgtk = imgtk
            self.panel.configure(image=imgtk)
            
            self.crack_count_label.config(text=f"裂缝数量: {count}")
            if alert:
                self.alert_label.config(text="警告：发现坑洞！")
            else:
                self.alert_label.config(text="")
        
        self.root.after(10, self.update_frame)
    
    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = CrackDetectionApp(root)
    root.mainloop()
```


