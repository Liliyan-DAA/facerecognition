import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import threading
import time


class FaceRecognitionApp:
    def get_cv2():
        """获取cv2模块的全局引用"""
        try:
            import cv2
            return cv2
        except ImportError:
            raise ImportError("OpenCV未安装，请运行: pip install opencv-python")

    def __init__(self, root):
        self.root = root
        self.root.title("人脸识别系统 - 提取版")
        self.root.geometry("900x600")

        # 清理旧的临时文件
        self.cleanup_temp_files()

        # 目标人脸
        self.target_face = None
        self.target_name = ""
        self.target_image_path = ""

        # 视频相关
        self.cap = None
        self.is_camera_running = False

        # 保存的识别结果
        self.last_detection_result = None
        self.detected_faces = []  # 存储检测到的人脸信息

        # 加载人脸检测器
        cascade_path = self.get_cascade_path()
        print(f"人脸检测器路径: {cascade_path}")

        if os.path.exists(cascade_path):
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            print("人脸检测器加载成功")
        else:
            print(f"警告: 人脸检测器文件不存在")
            messagebox.showwarning("警告", "未找到人脸检测器文件\n将使用简化版检测")
            self.face_cascade = self.create_simple_cascade()

        # 阈值
        self.threshold = 60

        # 创建界面
        self.create_interface()

        print("应用程序初始化完成")

    def cleanup_temp_files(self):
        """清理临时文件"""
        try:
            temp_dir = "temp"
            if os.path.exists(temp_dir):
                # 删除超过1小时的临时文件
                import time as time_module
                current_time = time_module.time()

                for filename in os.listdir(temp_dir):
                    file_path = os.path.join(temp_dir, filename)
                    if os.path.isfile(file_path):
                        file_age = current_time - os.path.getmtime(file_path)
                        if file_age > 3600:  # 1小时
                            os.remove(file_path)
                            print(f"已清理旧临时文件: {filename}")
        except Exception as e:
            print(f"清理临时文件时出错: {e}")

    def get_cascade_path(self):
        """获取级联分类器文件路径"""
        import cv2  # 确保使用全局的cv2

        # 尝试不同路径
        possible_paths = [
            "haarcascade_frontalface_default.xml",
            "cascade/haarcascade_frontalface_default.xml",
        ]

        # 检查cv2.data属性是否存在
        try:
            if hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
                path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                possible_paths.insert(0, path)
        except:
            pass

        for path in possible_paths:
            if os.path.exists(path):
                return path

        return "haarcascade_frontalface_default.xml"

    def create_simple_cascade(self):
        """创建简化的人脸检测器"""

        class SimpleFaceDetector:
            def detectMultiScale(self, image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)):
                height, width = image.shape[:2]

                # 简化的检测逻辑
                face_w = min(100, width // 3)
                face_h = min(100, height // 3)
                x = (width - face_w) // 2
                y = (height - face_h) // 3

                return [(x, y, face_w, face_h)]

        return SimpleFaceDetector()

    def create_interface(self):
        # 配置窗口
        self.root.configure(bg='#f0f0f0')

        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左侧控制面板
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", padding="10")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # 学习目标人物
        ttk.Label(control_frame, text="1. 学习目标人物",
                  font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(control_frame, text="姓名:").pack(anchor=tk.W)
        self.name_entry = ttk.Entry(control_frame, width=20)
        self.name_entry.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(control_frame, text="📷 上传目标照片",
                   command=self.upload_target_image,
                   style="Accent.TButton").pack(fill=tk.X, pady=(0, 5))

        ttk.Button(control_frame, text="🎥 摄像头拍照",
                   command=self.capture_from_camera).pack(fill=tk.X, pady=(0, 15))

        # 分割线
        ttk.Separator(control_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        # 检测设置
        ttk.Label(control_frame, text="2. 检测设置",
                  font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(control_frame, text="相似度阈值 (%):").pack(anchor=tk.W)
        self.threshold_var = tk.IntVar(value=self.threshold)

        threshold_frame = ttk.Frame(control_frame)
        threshold_frame.pack(fill=tk.X, pady=(5, 10))

        threshold_scale = ttk.Scale(threshold_frame, from_=30, to=90,
                                    variable=self.threshold_var, orient=tk.HORIZONTAL)
        threshold_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        self.threshold_label = ttk.Label(threshold_frame, text=f"{self.threshold}%",
                                         width=4)
        self.threshold_label.pack(side=tk.RIGHT)

        # 检测按钮
        ttk.Button(control_frame, text="🔍 在照片中检测",
                   command=self.detect_in_image,
                   style="Accent.TButton").pack(fill=tk.X, pady=(0, 5))

        ttk.Button(control_frame, text="📹 实时摄像头检测",
                   command=self.start_camera_detection).pack(fill=tk.X, pady=(0, 5))

        ttk.Button(control_frame, text="⏹ 停止摄像头",
                   command=self.stop_camera).pack(fill=tk.X, pady=(0, 15))
        ttk.Button(control_frame, text="💾 保存当前检测结果",
                   command=self.save_current_detection).pack(fill=tk.X, pady=(0, 5))
        # 分割线
        ttk.Separator(control_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        # 提取按钮
        ttk.Button(control_frame, text="👁️ 查看提取的人脸",
                   command=self.show_extracted_faces,
                   style="Success.TButton").pack(fill=tk.X, pady=(0, 10))

        # 状态显示
        status_frame = ttk.LabelFrame(control_frame, text="系统状态", padding="10")
        status_frame.pack(fill=tk.X, pady=(10, 0))

        self.status_label = ttk.Label(status_frame, text="✅ 就绪",
                                      font=('Arial', 9))
        self.status_label.pack(anchor=tk.W)

        self.info_label = ttk.Label(status_frame, text="请先上传目标人物照片",
                                    font=('Arial', 8), foreground='gray')
        self.info_label.pack(anchor=tk.W, pady=(5, 0))

        # 右侧图像显示区域
        display_frame = ttk.Frame(main_frame)
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 创建标签页
        self.notebook = ttk.Notebook(display_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # 标签页1: 检测结果
        result_frame = ttk.Frame(self.notebook)
        self.notebook.add(result_frame, text="检测结果")

        # 目标图像显示
        target_frame = ttk.LabelFrame(result_frame, text="目标人物", padding="10")
        target_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.target_canvas = tk.Canvas(target_frame, bg='#e0e0e0',
                                       highlightthickness=1, highlightbackground="#cccccc")
        self.target_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.target_text = self.target_canvas.create_text(200, 150,
                                                          text="未选择目标图像\n请点击左侧上传按钮",
                                                          font=('Arial', 11),
                                                          fill='#666666',
                                                          justify=tk.CENTER)

        # 结果图像显示
        result_display_frame = ttk.LabelFrame(result_frame, text="检测结果", padding="10")
        result_display_frame.pack(fill=tk.BOTH, expand=True)

        self.result_canvas = tk.Canvas(result_display_frame, bg='#e0e0e0',
                                       highlightthickness=1, highlightbackground="#cccccc")
        self.result_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.result_text = self.result_canvas.create_text(200, 150,
                                                          text="等待检测\n上传目标人物后开始检测",
                                                          font=('Arial', 11),
                                                          fill='#666666',
                                                          justify=tk.CENTER)

        # 绑定阈值变化事件
        self.threshold_var.trace("w", self.on_threshold_change)

        # 创建样式
        self.create_styles()

    def save_current_detection(self):
        """保存当前摄像头检测结果"""
        if not self.detected_faces:
            messagebox.showinfo("提示", "没有检测到人脸，请先进行检测")
            return

        # 询问用户是否保存
        result = messagebox.askyesno("保存", f"是否保存当前检测到的 {len(self.detected_faces)} 张人脸？")

        if result:
            # 可以添加保存到文件的功能
            save_path = filedialog.askdirectory(title="选择保存目录")
            if save_path:
                for i, face_info in enumerate(self.detected_faces):
                    face_img = face_info['image']
                    name = face_info['name']
                    confidence = face_info['confidence']

                    # 保存人脸图像
                    filename = f"{name}_{i + 1}_{confidence:.1f}%.jpg"
                    filepath = os.path.join(save_path, filename)
                    cv2.imwrite(filepath, face_img)

                messagebox.showinfo("成功", f"已保存 {len(self.detected_faces)} 张人脸到:\n{save_path}")

    def create_styles(self):
        style = ttk.Style()
        style.theme_use('clam')

        # 配置按钮样式
        style.configure('Accent.TButton',
                        background='#007acc',
                        foreground='white',
                        font=('Arial', 10, 'bold'),
                        padding=8)

        style.configure('Success.TButton',
                        background='#28a745',
                        foreground='white',
                        font=('Arial', 10, 'bold'),
                        padding=8)

        style.map('Accent.TButton',
                  background=[('active', '#005a9e'), ('pressed', '#004578')])

        style.map('Success.TButton',
                  background=[('active', '#218838'), ('pressed', '#1e7e34')])

    def on_threshold_change(self, *args):
        self.threshold_label.config(text=f"{self.threshold_var.get()}%")

    def upload_target_image(self):
        """上传目标图像"""
        try:
            filetypes = [
                ('图片文件', '*.jpg *.jpeg *.png *.bmp'),
                ('所有文件', '*.*')
            ]

            file_path = filedialog.askopenfilename(
                title="选择目标人物照片",
                filetypes=filetypes,
                initialdir=os.path.expanduser("~")
            )

            if file_path:
                print(f"选择的文件路径: {file_path}")

                if not os.path.exists(file_path):
                    messagebox.showerror("错误", f"文件不存在:\n{file_path}")
                    return

                file_size = os.path.getsize(file_path)
                if file_size == 0:
                    messagebox.showerror("错误", "文件为空")
                    return

                self.status_label.config(text="⏳ 正在加载图片...")
                self.root.update()

                threading.Thread(target=self.process_upload, args=(file_path,), daemon=True).start()

        except Exception as e:
            messagebox.showerror("错误", f"打开文件时出错:\n{str(e)}")
            self.status_label.config(text="❌ 上传失败")

    def process_upload(self, file_path):
        """处理上传的图片"""
        try:
            print(f"正在处理图片: {file_path}")

            # 确保文件存在
            if not os.path.exists(file_path):
                self.root.after(0, lambda: self.show_error(f"文件不存在: {file_path}"))
                return

            # 读取图片
            img = cv2.imread(file_path)

            # 如果OpenCV无法读取，尝试其他方法
            if img is None:
                print("使用OpenCV读取失败，尝试PIL方式...")
                from PIL import Image as PILImage

                try:
                    pil_img = PILImage.open(file_path)
                    pil_img = pil_img.convert('RGB')
                    img_array = np.array(pil_img)
                    img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                except Exception as pil_error:
                    print(f"PIL读取失败: {pil_error}")
                    self.root.after(0, lambda: self.show_error(f"无法读取图片文件:\n{file_path}"))
                    return

            if img is None or img.size == 0:
                self.root.after(0, lambda: self.show_error("无法读取图片或图片为空"))
                return

            print(f"图片读取成功，尺寸: {img.shape}")

            # 在主线程中调用learn_face
            self.root.after(0, lambda: self.learn_face(img, file_path))

        except Exception as e:
            print(f"处理图片时出错: {e}")
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.show_error(f"处理图片时出错:\n{str(e)}"))

    def preprocess_face(self, face_image):
        """
        预处理人脸图像，提高匹配准确性
        """
        # 确保是灰度图
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image.copy()
        # 1. 直方图均衡化 - 提高对比度
        gray = cv2.equalizeHist(gray)
        # 2. 高斯模糊降噪
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        # 3. 调整到标准大小（100x100）
        gray = cv2.resize(gray, (100, 100))

        return gray

    def learn_face(self, img, file_path):
        """学习人脸"""
        try:
            name = self.name_entry.get().strip()
            if not name:
                messagebox.showwarning("警告", "请输入人物姓名")
                self.status_label.config(text="❌ 请输入姓名")
                return

            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img.copy()

            # 人脸检测
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            if len(faces) == 0:
                messagebox.showwarning("警告", "未检测到人脸，请选择另一张照片")
                self.status_label.config(text="❌ 未检测到人脸")
                return

            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

            # 提取人脸区域
            face_region = gray[y:y + h, x:x + w]

            # 关键点：在这里添加预处理
            self.target_face = self.preprocess_face(face_region)

            # 保存原始彩色人脸用于显示
            self.target_face_original = img[y:y + h, x:x + w].copy()

            self.target_name = name
            self.target_image_path = file_path

            # 显示图像
            self.display_image(img, self.target_canvas, self.target_text)

            self.status_label.config(text=f"✅ 已学习: {name}")
            self.info_label.config(text=f"已学习 {name}，人脸尺寸: {w}x{h}")

            print(f"已学习人物: {name}, 预处理后人脸尺寸: {self.target_face.shape}")

        except Exception as e:
            messagebox.showerror("错误", f"学习人脸时出错:\n{str(e)}")
            self.status_label.config(text="❌ 学习失败")

    def show_error(self, message):
        """显示错误"""
        messagebox.showerror("错误", message)
        self.status_label.config(text="❌ 操作失败")

    def detect_in_image(self):
        """在图像中检测"""
        if self.target_face is None:
            messagebox.showwarning("警告", "请先学习目标人物")
            return

        try:
            filetypes = [
                ('图片文件', '*.jpg *.jpeg *.png *.bmp'),
                ('所有文件', '*.*')
            ]

            file_path = filedialog.askopenfilename(
                title="选择要检测的图像",
                filetypes=filetypes,
                initialdir=os.path.expanduser("~")
            )

            if file_path:
                self.status_label.config(text="⏳ 正在检测...")

                threading.Thread(target=self.process_image, args=(file_path,), daemon=True).start()

        except Exception as e:
            messagebox.showerror("错误", f"选择文件时出错:\n{str(e)}")

    def process_image(self, image_path):
        """处理图像检测"""
        try:
            # 读取图像
            img = cv2.imread(image_path)
            if img is None:
                img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)

            if img is None:
                raise Exception("无法读取图片文件")

            # 转换为灰度图
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img.copy()

            # 检测人脸
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)

            found_target = False
            self.detected_faces = []

            for (x, y, w, h) in faces:
                # 提取人脸区域
                current_face = gray[y:y + h, x:x + w]

                # 关键点：对检测到的人脸也进行预处理
                current_face_processed = self.preprocess_face(current_face)

                if self.target_face is not None:
                    # 确保目标人脸也已预处理
                    target_face_resized = cv2.resize(self.target_face,
                                                     (current_face_processed.shape[1], current_face_processed.shape[0]))

                    # 使用模板匹配
                    result = cv2.matchTemplate(current_face_processed, target_face_resized, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    confidence = max_val * 100

                    threshold = self.threshold_var.get()

                    print(f"检测到人脸，置信度: {confidence:.1f}%, 阈值: {threshold}%")

                    if confidence > threshold:
                        # 目标人物
                        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
                        cv2.putText(img, f"{self.target_name} ({confidence:.1f}%)",
                                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        found_target = True

                        # 保存检测到的人脸信息
                        face_img = img[y:y + h, x:x + w].copy()
                        self.detected_faces.append({
                            'image': face_img,
                            'x': x, 'y': y, 'w': w, 'h': h,
                            'name': self.target_name,
                            'confidence': confidence,
                            'is_target': True
                        })
                    else:
                        # 其他人脸
                        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.putText(img, f"Unknown ({confidence:.1f}%)",
                                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                        # 保存未知人脸信息
                        face_img = img[y:y + h, x:x + w].copy()
                        self.detected_faces.append({
                            'image': face_img,
                            'x': x, 'y': y, 'w': w, 'h': h,
                            'name': "Unknown",
                            'confidence': confidence,
                            'is_target': False
                        })

            # 保存完整检测结果
            self.last_detection_result = img.copy()

            self.root.after(0, lambda: self.show_result(img, found_target, len(faces)))

        except Exception as e:
            print(f"处理图像时出错: {e}")
            self.root.after(0, lambda: self.show_error(f"检测时出错:\n{str(e)}"))

    def show_result(self, img, found_target, face_count):
        """显示检测结果"""
        self.display_image(img, self.result_canvas, self.result_text)

        # 显示详细信息
        if self.detected_faces:
            target_count = sum(1 for f in self.detected_faces if f['is_target'])
            unknown_count = len(self.detected_faces) - target_count

            details = f"检测到 {len(self.detected_faces)} 张人脸\n"
            details += f"目标人物: {target_count} 张\n"
            details += f"未知人物: {unknown_count} 张"

            self.info_label.config(text=details)
        else:
            self.info_label.config(text="未检测到人脸")

        if found_target:
            self.status_label.config(text=f"✅ 找到目标人物")
        else:
            if face_count > 0:
                self.status_label.config(text=f"⚠ 未找到目标人物")
            else:
                self.status_label.config(text="⚠ 未检测到人脸")

    def show_extracted_faces(self):
        """在弹窗中显示提取的人脸"""
        if not self.detected_faces:
            # 提供更多调试信息
            if self.target_face is None:
                messagebox.showwarning("警告", "请先学习目标人物")
            elif self.is_camera_running:
                messagebox.showinfo("提示", "摄像头正在运行，请先停止摄像头\n或等待系统自动保存检测结果")
            else:
                messagebox.showwarning("警告", "没有检测到人脸\n请先进行照片检测或摄像头检测")
            return

        print(f"正在显示 {len(self.detected_faces)} 张提取的人脸")

        # 创建弹窗
        face_window = tk.Toplevel(self.root)
        face_window.title(f"提取的人脸 - {self.target_name}")
        face_window.geometry("800x600")

        # 创建滚动区域
        canvas_frame = ttk.Frame(face_window)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 添加滚动条
        canvas = tk.Canvas(canvas_frame, bg='#f5f5f5')
        scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        canvas.create_window((0, 0), window=scrollable_frame, anchor=tk.NW)

        def configure_scroll_region(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        scrollable_frame.bind("<Configure>", configure_scroll_region)

        # 统计目标人物和未知人物
        target_faces = [face for face in self.detected_faces if face['is_target']]
        unknown_faces = [face for face in self.detected_faces if not face['is_target']]

        # 显示目标人物
        if target_faces:
            ttk.Label(scrollable_frame, text=f"目标人物: {self.target_name} ({len(target_faces)}张)",
                      font=('Arial', 12, 'bold')).pack(anchor=tk.W, pady=(0, 10))

            target_frame = ttk.Frame(scrollable_frame)
            target_frame.pack(fill=tk.X, pady=(0, 20))

            for i, face_info in enumerate(target_faces):
                face_img = face_info['image']
                confidence = face_info['confidence']

                # 调整大小
                face_img_resized = cv2.resize(face_img, (150, 150))

                # 转换为RGB
                rgb_img = cv2.cvtColor(face_img_resized, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_img)
                imgtk = ImageTk.PhotoImage(pil_img)

                # 创建人脸显示框
                face_display_frame = ttk.LabelFrame(target_frame, text=f"第{i + 1}张 ({confidence:.1f}%)")
                face_display_frame.pack(side=tk.LEFT, padx=5, pady=5)

                label = ttk.Label(face_display_frame, image=imgtk)
                label.image = imgtk  # 保持引用
                label.pack(padx=5, pady=5)

                # 添加点击事件查看大图
                label.bind('<Button-1>', lambda e, img=face_img, num=i + 1:
                self.show_face_large(img, f"{self.target_name} - 第{num}张 ({confidence:.1f}%)"))

        # 显示未知人物
        if unknown_faces:
            ttk.Label(scrollable_frame, text=f"未知人物 ({len(unknown_faces)}张)",
                      font=('Arial', 12, 'bold')).pack(anchor=tk.W, pady=(10, 10))

            unknown_frame = ttk.Frame(scrollable_frame)
            unknown_frame.pack(fill=tk.X, pady=(0, 20))

            for i, face_info in enumerate(unknown_faces):
                face_img = face_info['image']
                confidence = face_info['confidence']

                # 调整大小
                face_img_resized = cv2.resize(face_img, (150, 150))

                # 转换为RGB
                rgb_img = cv2.cvtColor(face_img_resized, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_img)
                imgtk = ImageTk.PhotoImage(pil_img)

                # 创建人脸显示框
                face_display_frame = ttk.LabelFrame(unknown_frame, text=f"未知{i + 1} ({confidence:.1f}%)")
                face_display_frame.pack(side=tk.LEFT, padx=5, pady=5)

                label = ttk.Label(face_display_frame, image=imgtk)
                label.image = imgtk  # 保持引用
                label.pack(padx=5, pady=5)

                # 添加点击事件查看大图
                label.bind('<Button-1>', lambda e, img=face_img, num=i + 1:
                self.show_face_large(img, f"未知人物 - 第{num}张 ({confidence:.1f}%)"))

        # 如果没有提取到人脸
        if not self.detected_faces:
            ttk.Label(scrollable_frame, text="没有提取到人脸",
                      font=('Arial', 12), foreground='gray').pack(pady=50)

        # 添加关闭按钮
        button_frame = ttk.Frame(face_window)
        button_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        ttk.Button(button_frame, text="关闭",
                   command=face_window.destroy).pack(side=tk.RIGHT)

    def show_face_large(self, face_img, title):
        """显示单张人脸大图"""
        large_window = tk.Toplevel(self.root)
        large_window.title(title)
        large_window.geometry("400x450")

        # 调整图片大小
        height, width = face_img.shape[:2]
        scale = 350 / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)

        face_img_resized = cv2.resize(face_img, (new_width, new_height))

        # 转换为RGB
        rgb_img = cv2.cvtColor(face_img_resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        imgtk = ImageTk.PhotoImage(pil_img)

        # 显示图片
        canvas = tk.Canvas(large_window, width=new_width, height=new_height, bg='black')
        canvas.pack(pady=10)
        canvas.create_image(new_width // 2, new_height // 2, anchor=tk.CENTER, image=imgtk)
        canvas.image = imgtk

        # 添加关闭按钮
        ttk.Button(large_window, text="关闭",
                   command=large_window.destroy).pack(pady=10)

    # 以下是摄像头相关方法
    def capture_from_camera(self):
        """从摄像头拍照"""
        try:
            self.status_label.config(text="⏳ 正在打开摄像头...")

            camera_window = tk.Toplevel(self.root)
            camera_window.title("摄像头拍照")
            camera_window.geometry("640x520")
            camera_window.configure(bg='#f0f0f0')

            video_frame = ttk.Frame(camera_window)
            video_frame.pack(pady=10)

            camera_canvas = tk.Canvas(video_frame, width=640, height=480, bg='black')
            camera_canvas.pack()

            button_frame = ttk.Frame(camera_window)
            button_frame.pack(pady=10)

            capture_btn = ttk.Button(button_frame, text="📸 拍照",
                                     command=lambda: self.take_photo(cap, camera_window),
                                     style="Accent.TButton")
            capture_btn.pack(side=tk.LEFT, padx=5)

            cancel_btn = ttk.Button(button_frame, text="取消",
                                    command=camera_window.destroy)
            cancel_btn.pack(side=tk.LEFT, padx=5)

            cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                messagebox.showerror("错误", "无法打开摄像头")
                camera_window.destroy()
                return

            def update_frame():
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    img = img.resize((640, 480), Image.Resampling.LANCZOS)
                    imgtk = ImageTk.PhotoImage(image=img)

                    camera_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
                    camera_canvas.image = imgtk

                    camera_canvas.after(10, update_frame)

            update_frame()

            def on_closing():
                cap.release()
                camera_window.destroy()
                self.status_label.config(text="✅ 就绪")

            camera_window.protocol("WM_DELETE_WINDOW", on_closing)

        except Exception as e:
            messagebox.showerror("错误", f"打开摄像头时出错:\n{str(e)}")
            self.status_label.config(text="❌ 摄像头错误")

    def take_photo(self, cap, window):
        """拍照"""
        try:
            ret, frame = cap.read()
            if ret:
                temp_file = "temp_capture.jpg"
                cv2.imwrite(temp_file, frame)

                cap.release()
                window.destroy()

                self.status_label.config(text="⏳ 处理拍照图片...")
                threading.Thread(target=self.process_upload, args=(temp_file,), daemon=True).start()
        except Exception as e:
            messagebox.showerror("错误", f"拍照时出错:\n{str(e)}")

    def test_camera(self):
        """测试摄像头是否能正常工作"""
        try:
            test_cap = cv2.VideoCapture(0)

            if not test_cap.isOpened():
                messagebox.showerror("摄像头错误",
                                     "无法打开摄像头\n请检查：\n"
                                     "1. 摄像头是否连接\n"
                                     "2. 摄像头是否被其他程序占用\n"
                                     "3. 是否有摄像头权限")
                return False

            # 测试读取几帧
            for i in range(10):
                ret, frame = test_cap.read()
                if ret:
                    print(f"摄像头测试成功，帧大小: {frame.shape}")
                    test_cap.release()
                    return True
                else:
                    print(f"第{i + 1}帧读取失败")

            test_cap.release()
            messagebox.showwarning("摄像头测试", "摄像头能打开但无法读取图像")
            return False

        except Exception as e:
            print(f"摄像头测试异常: {e}")
            messagebox.showerror("摄像头错误", f"摄像头测试异常:\n{str(e)}")
            return False

    def start_camera_detection(self):
        """开始摄像头实时检测"""
        if self.target_face is None:
            messagebox.showwarning("警告", "请先学习目标人物")
            return

        if self.is_camera_running:
            messagebox.showinfo("提示", "摄像头已经在运行")
            return

        # 测试摄像头
        if not self.test_camera():
            return

        self.status_label.config(text="⏳ 正在启动摄像头...")
        self.root.update()

        try:
            self.cap = cv2.VideoCapture(0)

            # 设置摄像头参数
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            if not self.cap.isOpened():
                messagebox.showerror("错误", "无法打开摄像头")
                self.status_label.config(text="❌ 摄像头打开失败")
                return

            self.is_camera_running = True
            self.status_label.config(text="📹 摄像头检测中...")
            self.info_label.config(text="正在检测目标人物...")

            # 启动检测线程
            threading.Thread(target=self.camera_detection_loop, daemon=True).start()

            print("摄像头检测已启动")

        except Exception as e:
            messagebox.showerror("错误", f"启动摄像头时出错:\n{str(e)}")
            self.status_label.config(text="❌ 摄像头错误")
            if self.cap:
                self.cap.release()
                self.cap = None

    def camera_detection_loop(self):
        """摄像头检测循环"""
        try:
            while self.is_camera_running and self.cap is not None:
                ret, frame = self.cap.read()

                if not ret:
                    print("摄像头读取失败，尝试重新连接...")
                    time.sleep(1)

                    # 尝试重新连接
                    self.cap.release()
                    self.cap = cv2.VideoCapture(0)
                    continue

                try:
                    processed_frame = self.process_camera_frame(frame)
                    self.display_video_frame(processed_frame)
                except Exception as e:
                    print(f"处理帧时出错: {e}")
                    # 显示原始帧
                    self.display_video_frame(frame)

                # 控制帧率
                time.sleep(0.03)  # 约30fps

        except Exception as e:
            print(f"摄像头检测循环出错: {e}")
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.stop_camera())

    def capture_from_camera(self):
        """从摄像头拍照"""
        try:
            self.status_label.config(text="⏳ 正在打开摄像头...")

            camera_window = tk.Toplevel(self.root)
            camera_window.title("摄像头拍照")
            camera_window.geometry("640x520")
            camera_window.configure(bg='#f0f0f0')

            video_frame = ttk.Frame(camera_window)
            video_frame.pack(pady=10)

            camera_canvas = tk.Canvas(video_frame, width=640, height=480, bg='black')
            camera_canvas.pack()

            button_frame = ttk.Frame(camera_window)
            button_frame.pack(pady=10)

            # 创建一个变量来存储当前帧
            current_frame = [None]  # 使用列表以便在闭包中修改

            def update_frame():
                ret, frame = cap.read()
                if ret:
                    current_frame[0] = frame  # 存储当前帧
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    img = img.resize((640, 480), Image.Resampling.LANCZOS)
                    imgtk = ImageTk.PhotoImage(image=img)

                    camera_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
                    camera_canvas.image = imgtk

                    camera_canvas.after(10, update_frame)

            def take_photo():
                """拍照"""
                if current_frame[0] is not None:
                    # 创建临时文件路径
                    temp_dir = "temp"
                    os.makedirs(temp_dir, exist_ok=True)
                    temp_file = os.path.join(temp_dir, f"capture_{int(time.time())}.jpg")

                    # 保存照片
                    cv2.imwrite(temp_file, current_frame[0])

                    print(f"照片已保存到: {temp_file}")

                    # 关闭摄像头和窗口
                    if cap:
                        cap.release()
                    camera_window.destroy()

                    self.status_label.config(text="⏳ 处理拍照图片...")

                    # 在后台线程中处理上传
                    threading.Thread(
                        target=self.process_upload,
                        args=(temp_file,),
                        daemon=True
                    ).start()
                else:
                    messagebox.showwarning("警告", "无法捕获图像，请重试")

            capture_btn = ttk.Button(
                button_frame,
                text="📸 拍照",
                command=take_photo,
                style="Accent.TButton"
            )
            capture_btn.pack(side=tk.LEFT, padx=5)

            cancel_btn = ttk.Button(
                button_frame,
                text="取消",
                command=camera_window.destroy
            )
            cancel_btn.pack(side=tk.LEFT, padx=5)

            # 打开摄像头
            cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                messagebox.showerror("错误", "无法打开摄像头")
                camera_window.destroy()
                self.status_label.config(text="❌ 摄像头错误")
                return

            # 设置摄像头参数
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            self.status_label.config(text="✅ 摄像头已打开")
            update_frame()

            def on_closing():
                """窗口关闭时的清理"""
                if cap:
                    cap.release()
                camera_window.destroy()
                self.status_label.config(text="✅ 就绪")

            camera_window.protocol("WM_DELETE_WINDOW", on_closing)

        except Exception as e:
            messagebox.showerror("错误", f"打开摄像头时出错:\n{str(e)}")
            self.status_label.config(text="❌ 摄像头错误")

    def process_camera_frame(self, frame):
        """处理摄像头帧"""
        try:
            # 缩小图像以提高处理速度
            scale = 0.5
            small_frame = cv2.resize(frame, None, fx=scale, fy=scale)

            # 转换为灰度图
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

            # 直方图均衡化
            gray = cv2.equalizeHist(gray)

            # 检测人脸
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=7,
                minSize=(40, 40),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            found_target = False
            frame_detected_faces = []  # 临时存储这一帧检测到的人脸

            for (x, y, w, h) in faces:
                # 将坐标转换回原始尺寸
                x, y, w, h = [int(v / scale) for v in [x, y, w, h]]

                # 提取人脸区域
                face_region = frame[y:y + h, x:x + w]

                if len(face_region) == 0:  # 确保人脸区域有效
                    continue

                if len(face_region.shape) == 3:
                    face_gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
                else:
                    face_gray = face_region

                # 预处理人脸
                processed_face = self.preprocess_face(face_gray)

                if self.target_face is not None:
                    try:
                        # 确保目标人脸已预处理
                        if not hasattr(self, 'target_face_processed'):
                            self.target_face_processed = cv2.resize(self.target_face, (100, 100))

                        # 使用直方图对比
                        hist1 = cv2.calcHist([processed_face], [0], None, [256], [0, 256])
                        hist2 = cv2.calcHist([self.target_face_processed], [0], None, [256], [0, 256])

                        cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
                        cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)

                        similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
                        confidence = max(0, (similarity + 1) / 2 * 100)

                        threshold = self.threshold_var.get()

                        if confidence > threshold:
                            # 目标人物
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                            cv2.putText(frame, f"{self.target_name}",
                                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                            cv2.putText(frame, f"{confidence:.1f}%",
                                        (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            found_target = True

                            # 保存人脸信息
                            frame_detected_faces.append({
                                'image': face_region.copy(),
                                'x': x, 'y': y, 'w': w, 'h': h,
                                'name': self.target_name,
                                'confidence': confidence,
                                'is_target': True
                            })
                        else:
                            # 其他人脸
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                            cv2.putText(frame, "Unknown",
                                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
                            cv2.putText(frame, f"{confidence:.1f}%",
                                        (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

                            # 保存未知人脸信息
                            frame_detected_faces.append({
                                'image': face_region.copy(),
                                'x': x, 'y': y, 'w': w, 'h': h,
                                'name': "Unknown",
                                'confidence': confidence,
                                'is_target': False
                            })

                    except Exception as e:
                        print(f"人脸匹配错误: {e}")
                        cv2.rectangle(frame, (x, y), (x + w, x + h), (0, 255, 255), 2)
                        cv2.putText(frame, "Error",
                                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)

            # 更新最近一次检测到的人脸
            if frame_detected_faces:
                self.detected_faces = frame_detected_faces
                print(f"摄像头检测保存了 {len(frame_detected_faces)} 张人脸")

            # 在左上角显示状态
            status_text = f"目标: {self.target_name}"
            status_color = (0, 255, 0) if found_target else (0, 0, 255)
            cv2.putText(frame, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

            # 显示检测到的人脸数量
            cv2.putText(frame, f"检测到 {len(faces)} 张人脸", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            return frame

        except Exception as e:
            print(f"处理摄像头帧时出错: {e}")
            import traceback
            traceback.print_exc()
            return frame
        except Exception as e:
            print(f"处理摄像头帧时出错: {e}")
            import traceback
            traceback.print_exc()
            return frame

    def stop_camera(self):
        """停止摄像头"""
        self.is_camera_running = False
        if self.cap:
            self.cap.release()
            self.cap = None

        # 不清空detected_faces，保留最后一次检测结果
        if self.detected_faces:
            self.status_label.config(text=f"✅ 摄像头已停止 - 保存了 {len(self.detected_faces)} 张人脸")
        else:
            self.status_label.config(text="✅ 摄像头已停止")

        self.info_label.config(text="摄像头检测已停止，可查看提取的人脸")

    def display_image(self, img, canvas, text_item):
        """在画布上显示图像"""


        try:
            height, width = img.shape[:2]
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

            if canvas_width > 1 and canvas_height > 1:
                scale = min(canvas_width / width, canvas_height / height)
                new_width = int(width * scale)
                new_height = int(height * scale)

                img_resized = cv2.resize(img, (new_width, new_height))

                if len(img_resized.shape) == 2:
                    rgb_img = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
                else:
                    rgb_img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

                pil_img = Image.fromarray(rgb_img)
                imgtk = ImageTk.PhotoImage(image=pil_img)

                canvas.delete("all")
                canvas.create_image(canvas_width // 2, canvas_height // 2,
                                    anchor=tk.CENTER, image=imgtk)
                canvas.image = imgtk
            else:
                canvas.config(width=400, height=300)
                self.root.after(100, lambda: self.display_image(img, canvas, text_item))

        except Exception as e:
            print(f"显示图像时出错: {e}")

    def display_video_frame(self, frame):
        """显示视频帧"""
        # 保存当前帧用于后续查看
        self.last_video_frame = frame.copy()

        # 更新显示
        self.root.after(0, lambda: self._update_video_frame(frame))

    def _update_video_frame(self, frame):
        """在主线程中更新视频帧"""
        self.display_image(frame, self.result_canvas, self.result_text)

    def on_closing(self):
        """窗口关闭时的清理"""
        self.stop_camera()
        self.root.destroy()


def check_dependencies():
    """检查依赖库"""
    required_libraries = [
        ('opencv-python', 'cv2'),
        ('Pillow', 'PIL'),
        ('numpy', 'numpy')
    ]

    missing_libs = []

    for lib_name, import_name in required_libraries:
        try:
            if import_name == 'PIL':
                import PIL
            elif import_name == 'cv2':
                import cv2
                print(f"✓ OpenCV版本: {cv2.__version__}")
            elif import_name == 'numpy':
                import numpy as np
                print(f"✓ NumPy版本: {np.__version__}")
        except ImportError:
            missing_libs.append(lib_name)

    if missing_libs:
        print("\n❌ 缺少以下库:")
        for lib in missing_libs:
            print(f"  - {lib}")

        install = input("\n是否要自动安装缺失的库? (y/n): ")
        if install.lower() == 'y':
            import subprocess
            for lib in missing_libs:
                print(f"正在安装 {lib}...")
                subprocess.call(['pip', 'install', lib])

            print("\n✅ 安装完成! 请重新运行程序。")
        else:
            print("\n请手动安装缺失的库:")
            print("pip install opencv-python pillow numpy")

        return False

    return True


def main():
    print("=" * 50)
    print("人脸识别系统 - 提取版")
    print("=" * 50)

    # 检查依赖
    if not check_dependencies():
        input("\n按Enter键退出...")
        return

    # 创建主窗口
    root = tk.Tk()

    try:
        app = FaceRecognitionApp(root)

        # 设置关闭事件
        root.protocol("WM_DELETE_WINDOW", app.on_closing)

        # 运行主循环
        root.mainloop()

    except Exception as e:
        # 显示详细错误信息
        error_msg = f"启动应用程序时出错:\n\n{str(e)}\n\n"
        error_msg += "请确保:\n"
        error_msg += "1. 已安装所有依赖库\n"
        error_msg += "2. 摄像头正常工作\n"
        error_msg += "3. 有足够的磁盘空间\n"

        # 创建简单窗口显示错误
        error_window = tk.Tk()
        error_window.title("严重错误")
        error_window.geometry("500x300")

        tk.Label(error_window, text="❌ 应用程序启动失败",
                 font=('Arial', 14, 'bold'), fg='red').pack(pady=20)

        tk.Label(error_window, text=error_msg,
                 font=('Arial', 10), justify=tk.LEFT, wraplength=450).pack(pady=10, padx=20)

        tk.Button(error_window, text="退出",
                  command=error_window.quit, width=10).pack(pady=20)

        print(f"启动错误: {e}")
        import traceback
        traceback.print_exc()

        error_window.mainloop()

if __name__ == "__main__":
    main()