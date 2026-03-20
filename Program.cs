using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using System;
using System.Diagnostics;
using System.Drawing;

namespace FaceSeekerDemo
{
    // 替代TickMeter的计时器类
    public class TimerUtil
    {
        private Stopwatch _stopwatch;
        private long _frameCount;
        public TimerUtil()
        {
            _stopwatch = new Stopwatch();
            _frameCount = 0;
        }
        public void Start()
        {
            _stopwatch.Start();
            _frameCount = 0;
        }
        public void Stop()
        {
            _stopwatch.Stop();
        }
        public void Reset()
        {
            _stopwatch.Reset();
            _frameCount = 0;
        }
        public double Fps
        {
            get
            {
                if (_stopwatch.Elapsed.TotalSeconds > 0) return _frameCount / _stopwatch.Elapsed.TotalSeconds;
                return 0;
            }
        }
        public void IncrementFrame()
        {
            _frameCount++;
        }
    }

    // 命令行参数类
    public class CommandLineArgs
    {
        public string Image1 { get; set; }
        public string Image2 { get; set; }
        public string Video { get; set; }
        public float Scale { get; set; } = 1.0f;
        public string FaceDetectionModel { get; set; } = "face_detection_yunet_2023mar.onnx";
        public string FaceRecognitionModel { get; set; } = "face_recognition_sface_2021dec.onnx";
        public float ScoreThreshold { get; set; } = 0.9f;
        public float NmsThreshold { get; set; } = 0.3f;
        public int TopK { get; set; } = 5000;
        public bool Save { get; set; } = false;
    }

    internal class Program
    {        

        // 字符串转布尔值
        private static bool StrToBool(string v)
        {
            var trueValues = new[] { "on", "yes", "true", "y", "t" };
            var falseValues = new[] { "off", "no", "false", "n", "f" };
            if (Array.Exists(trueValues, x => x.Equals(v, StringComparison.OrdinalIgnoreCase)))
                return true;
            else if (Array.Exists(falseValues, x => x.Equals(v, StringComparison.OrdinalIgnoreCase)))
                return false;
            else
                throw new NotImplementedException($"无法将 '{v}' 转换为布尔值");
        }

        // 解析命令行参数
        private static CommandLineArgs ParseArguments(string[] args)
        {
            var arguments = new CommandLineArgs();
            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "--image1":
                    case "-i1":
                        if (i + 1 < args.Length) arguments.Image1 = args[++i];
                        break;
                    case "--image2":
                    case "-i2":
                        if (i + 1 < args.Length) arguments.Image2 = args[++i];
                        break;
                    case "--video":
                    case "-v":
                        if (i + 1 < args.Length) arguments.Video = args[++i];
                        break;
                    case "--scale":
                    case "-sc":
                        if (i + 1 < args.Length && float.TryParse(args[++i], out float scale))
                            arguments.Scale = scale;
                        break;
                    case "--face_detection_model":
                    case "-fd":
                        if (i + 1 < args.Length) arguments.FaceDetectionModel = args[++i];
                        break;
                    case "--face_recognition_model":
                    case "-fr":
                        if (i + 1 < args.Length) arguments.FaceRecognitionModel = args[++i];
                        break;
                    case "--score_threshold":
                        if (i + 1 < args.Length && float.TryParse(args[++i], out float scoreThreshold))
                            arguments.ScoreThreshold = scoreThreshold;
                        break;
                    case "--nms_threshold":
                        if (i + 1 < args.Length && float.TryParse(args[++i], out float nmsThreshold))
                            arguments.NmsThreshold = nmsThreshold;
                        break;
                    case "--top_k":
                        if (i + 1 < args.Length && int.TryParse(args[++i], out int topK))
                            arguments.TopK = topK;
                        break;
                    case "--save":
                    case "-s":
                        if (i + 1 < args.Length) arguments.Save = StrToBool(args[++i]);
                        break;
                }
            }
            return arguments;
        }

        // 可视化函数
        private static void Visualize(Mat input, Mat faces, double fps, int thickness = 2)
        {
            if (faces == null || faces.IsEmpty) return;
            MCvScalar green = new MCvScalar(0, 255, 0);
            MCvScalar[] landmarkColors =
            {
                new MCvScalar(255, 0, 0),    // 右眼 - 蓝色
                new MCvScalar(0, 0, 255),    // 左眼 - 红色
                new MCvScalar(0, 255, 0),    // 鼻子 - 绿色
                new MCvScalar(255, 0, 255),  // 右嘴角 - 紫色
                new MCvScalar(0, 255, 255)   // 左嘴角 - 黄色
            };
            for (int idx = 0; idx < faces.Rows; idx++)
            {
                // 获取所有人脸数据
                float[,] allFaceData = (float[,])faces.GetData();
                // 或者获取特定行的数据
                float[] faceData = new float[15]; // 假设每行15个值（x, y, w, h, 5个关键点，得分）
                for (int j = 0; j < 15; j++)
                {
                    // 使用 GetData 方法获取单个值
                    faceData[j] = allFaceData[idx, j];
                }
                Console.WriteLine($"人脸 {idx}, 左上角坐标: ({faceData[0]:F0}, {faceData[1]:F0}), " +
                                $"框宽度: {faceData[2]:F0}, 框高度: {faceData[3]:F0}, 得分: {faceData[14]:F2}");
                // 绘制人脸框
                Rectangle rect = new Rectangle((int)faceData[0], (int)faceData[1], (int)faceData[2], (int)faceData[3]);
                CvInvoke.Rectangle(input, rect, green, thickness);
                // 绘制人脸关键点
                for (int j = 0; j < 5; j++)
                {
                    Point pt = new Point((int)faceData[4 + j * 2], (int)faceData[5 + j * 2]);
                    CvInvoke.Circle(input, pt, 2, landmarkColors[j], thickness);
                }
            }
            // 显示FPS
            CvInvoke.PutText(input, $"FPS: {fps:F2}", new Point(1, 16), FontFace.HersheySimplex, 0.5, green, 2);
        }

        static void Main(string[] args)
        {
            // 解析命令行参数
            CommandLineArgs cmdArgs = ParseArguments(args);
            
            try
            {
                // 检查模型文件是否存在
                if (!File.Exists(cmdArgs.FaceDetectionModel))
                {
                    Console.WriteLine($"错误: 找不到人脸检测模型文件 '{cmdArgs.FaceDetectionModel}'");
                    Console.WriteLine("请从 https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet 下载模型");
                    return;
                }
                // 创建人脸检测器 [7](@ref)
                var detector = new Emgu.CV.FaceDetectorYN(
                    cmdArgs.FaceDetectionModel,
                    "",
                    new Size(320, 320),
                    scoreThreshold: cmdArgs.ScoreThreshold,
                    nmsThreshold: cmdArgs.NmsThreshold,
                    topK: cmdArgs.TopK
                );
                if (detector == null)
                {
                    Console.WriteLine("无法创建人脸检测器");
                    return;
                }
                TimerUtil timer = new TimerUtil();
                // 如果输入是图像
                if (!string.IsNullOrEmpty(cmdArgs.Image1))
                {
                    Mat img1 = CvInvoke.Imread(cmdArgs.Image1);
                    if (img1.IsEmpty)
                    {
                        Console.WriteLine($"无法读取图像: {cmdArgs.Image1}");
                        return;
                    }
                    int img1Width = (int)(img1.Width * cmdArgs.Scale);
                    int img1Height = (int)(img1.Height * cmdArgs.Scale);

                    Mat newimg = new Mat();
                    CvInvoke.Resize(img1, newimg, new Size(img1Width, img1Height));
                    img1 = newimg;
                    timer.Start();
                    detector.InputSize = new Size(img1Width, img1Height);
                    Mat faces1 = new Mat();
                    detector.Detect(img1, faces1);
                    timer.Stop();
                    if (faces1.IsEmpty)
                    {
                        throw new Exception($"无法在 {cmdArgs.Image1} 中找到人脸");
                    }
                    Visualize(img1, faces1, timer.Fps);
                    if (cmdArgs.Save)
                    {
                        Console.WriteLine("结果已保存到 result.jpg\n");
                        CvInvoke.Imwrite("result.jpg", img1);
                    }
                    CvInvoke.Imshow("image1", img1);
                    if (!string.IsNullOrEmpty(cmdArgs.Image2))
                    {
                        // 检查识别模型文件是否存在
                        if (!File.Exists(cmdArgs.FaceRecognitionModel))
                        {
                            Console.WriteLine($"错误: 找不到人脸识别模型文件 '{cmdArgs.FaceRecognitionModel}'");
                            Console.WriteLine("请从 https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface 下载模型");
                            return;
                        }
                        Mat img2 = CvInvoke.Imread(cmdArgs.Image2);
                        if (img2.IsEmpty)
                        {
                            Console.WriteLine($"无法读取图像: {cmdArgs.Image2}");
                            return;
                        }
                        int img2Width = (int)(img2.Width * cmdArgs.Scale);
                        int img2Height = (int)(img2.Height * cmdArgs.Scale);
                        Mat newimg2 = new Mat();
                        CvInvoke.Resize(img2, newimg2, new Size(img2Width, img2Height));
                        img2 = newimg2;

                        timer.Reset();
                        timer.Start();
                        detector.InputSize = new Size(img2Width, img2Height);
                        Mat faces2 = new Mat();
                        detector.Detect(img2, faces2);
                        timer.Stop();
                        if (faces2.IsEmpty)
                        {
                            throw new Exception($"在 {cmdArgs.Image2} 中找不到人脸");
                        }
                        Visualize(img2, faces2, timer.Fps);
                        CvInvoke.Imshow("image2", img2);
                        // 创建人脸识别器
                        var recognizer = new Emgu.CV.FaceRecognizerSF(cmdArgs.FaceRecognitionModel, "", 0, 0);
                        // 对齐人脸
                        Mat face1Align = new Mat();
                        Mat face2Align = new Mat();
                        recognizer.AlignCrop(img1, faces1.Row(0), face1Align);
                        recognizer.AlignCrop(img2, faces2.Row(0), face2Align);
                        // 提取特征
                        Mat face1Feature = new Mat();
                        Mat face2Feature = new Mat();
                        recognizer.Feature(face1Align, face1Feature);
                        recognizer.Feature(face2Align, face2Feature);
                        double cosineSimilarityThreshold = 0.363;
                        double l2SimilarityThreshold = 1.128;
                        // 计算相似度
                        double cosineScore = recognizer.Match(face1Feature, face2Feature, FaceRecognizerSF.DisType.Cosine);
                        double l2Score = recognizer.Match(face1Feature, face2Feature, FaceRecognizerSF.DisType.NormL2);
                        string msg = cosineScore >= cosineSimilarityThreshold ? "相同的身份" : "不同的身份";
                        Console.WriteLine($"他们具有{msg}。余弦相似度：{cosineScore}，阈值：{cosineSimilarityThreshold} (值越高相似度越高，最大值1.0)。");
                        msg = l2Score <= l2SimilarityThreshold ? "相同的身份" : "不同的身份";
                        Console.WriteLine($"他们具有{msg}。NormL2距离：{l2Score}，阈值：{l2SimilarityThreshold} (值越低相似度越高，最小值0.0)。");
                    }
                    CvInvoke.WaitKey(0);
                }
                else // 使用摄像头或视频
                {
                    VideoCapture cap;
                    if (!string.IsNullOrEmpty(cmdArgs.Video))
                    {
                        cap = new VideoCapture(cmdArgs.Video);
                    }
                    else
                    {
                        cap = new VideoCapture(0); // 默认摄像头
                    }
                    if (!cap.IsOpened)
                    {
                        Console.WriteLine("无法打开摄像头或视频文件");
                        return;
                    }
                    int frameWidth = (int)(cap.Get(CapProp.FrameWidth) * cmdArgs.Scale);
                    int frameHeight = (int)(cap.Get(CapProp.FrameHeight) * cmdArgs.Scale);
                    detector.InputSize = new Size(frameWidth, frameHeight);
                    timer.Reset();
                    timer.Start();
                    Mat frame = new Mat();
                    while (CvInvoke.WaitKey(1) == -1) // 无按键按下
                    {
                        if (!cap.Read(frame) || frame.IsEmpty)
                        {
                            Console.WriteLine("没有抓取到帧！");
                            break;
                        }
                        CvInvoke.Resize(frame, frame, new Size(frameWidth, frameHeight));
                        // 推理
                        Mat faces = new Mat();
                        detector.Detect(frame, faces);
                        timer.IncrementFrame();
                        // 绘制结果
                        Visualize(frame, faces, timer.Fps);
                        // 显示结果
                        CvInvoke.Imshow("Live", frame);
                    }
                    timer.Stop();
                    cap.Release();
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"发生错误: {ex.Message}");
            }
            finally
            {
                CvInvoke.DestroyAllWindows();
            }
        }
    }


}
