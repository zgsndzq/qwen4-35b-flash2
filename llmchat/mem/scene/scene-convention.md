场景约定（参考图 → Three.js）

坐标系与单位：

y 轴向上，右手系。

1 世界单位 = 1 米。

地面是 y = 0 的水平面。

默认相机位于 (0, 8, 16)，看向 (0, 2, 0)，fov 55。

参考图的"正前方"对应 -z 方向；画面越深处，z 越小（越负）。

尺度锚点：成年站立人物高 1.7 米，图中其他物体的尺寸据此推算。

输出约定：

单个 HTML 文件。Three.js 只用 core ES module（0.160.0，cdnjs 那个地址），
不引 addons，不引 examples/js，相机控制手写进文件内。

所有物体由顶部一个 SCENE 数据数组驱动，每项形如：
{name, kind, pos:[x,y,z], rot:[x,y,z], size:{...}, color:0xRRGGBB, params:{...}}

kind 只允许这几种基元：box / cylinder / cone / sphere / icosahedron / plane / lathe / group。

材质统一用 MeshStandardMaterial。

灯光一盏 HemisphereLight，加一盏会投影的 DirectionalLight；
投影方向照参考图里的影子来定。

文件顶部留一个 const PARAMS = {...}，放可调的总量：数量、密度、随机种子、整体色调。

工作方式：

先在回答里列出 6~10 条你在参考图中看到的证据，一条一行：有什么物体、
彼此相对位置、大致比例、材质观感、光照方向、整体色调。

然后再写代码。

拿不准的尺寸、被遮挡的部位、无法判断的深度，写成代码注释，并在回答末尾单独列出，
不要沉默地猜。

目标是抓住参考图的气质与布局，不是逐像素复刻几何。
