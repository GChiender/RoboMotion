"""Publish measured-only comparisons. No subtraction from historical model timing."""
from pathlib import Path
import json,sys
from .transport_bench import read

def run(out):
    meta=json.loads((out/'summary.json').read_text())
    old=meta['baseline']
    data={(x['group'],x['series']):x for x in read(out/'耗时ms.csv')}
    def lines(items):
        records=['|条件|条带数|次数|P50|P95|P99|最大|标准差|同图节省中位|较快组数|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for group,title in items:
            for n in ('1','2','4'):
                row=data[group,n]
                q='|'.join(f"{float(row[k]):.3f}" for k in ('p50','p95','p99','max','sd'))
                delta=data.get((group,'gain'+n))
                s='—|—' if not delta else f"{float(delta['p50']):+.3f}|{delta['positive']}/{delta['n']}"
                records.append(f"|{title}|{n}|{row['n']}|{q}|{s}|")
        return '\n'.join(records)
    single=lines([('all','D 全部图像'),('sample','分散 260 张'),('D1933-video0','D1933 后摄'),
                  ('D1940-video0','D1940 后摄'),('D799-video0','D799 后摄')])
    queue=lines([('later','仅后摄'),('sync','双摄同时'),('D1933-later','D1933 仅后摄')])
    doc=f"""# P30W 双摄图像的分条缩放

D 场两摄的 10,602 张 RGB 输入，整图、两条、四条的输出逐像素一致。单图单独执行优先试两条，四条在全场的 P99 和最慢耗时更高。双摄同时请求时保留整图。能否解决超期仍须在完整流程复测。

## 为什么测 D1933

原整链序号 8069 取 D1933 图像，按 D2775 的传输样本排时。两侧到达差 {old['gap']/1e6:.3f} ms。先到前摄从解码结束到准备完成用 {old['front']/1e6:.3f} ms，后到后摄用 {old['rear']/1e6:.3f} ms，含调用前核验和调度。原整链耗时 {old['model_pipeline']/1e6:.3f} ms，超期 {-old['slack']/1e6:.3f} ms。原样本不能拆出其中的 CPU 抢占。这里仅测试缩放，不将差值扣到原计时上。

## 完整性与测量范围

- OpenCV {meta['meta']['cv2']} 单线程，INTER_AREA 将 1280×720 缩至 576×320。分成两条时，360 行输入对应 160 行输出。四条用 180 和 80 行。每条高比保持 9∶4，源边界均为整数行。输出每次新建，用目标行视图直接写入，不额外拼接。只有这个尺寸、类型和实现经过验证。
- 先以网格、棋盘、跨边界色带、固定种子噪声、纯白和纯黑检查接缝。然后用 D1933、D1940、D799 的六张图做 32 轮，再取序号 1 起每隔 41 的 130 对，最后遍历 0–5300 的两摄。每张核对压缩包摘要，整图作基准，逐通道比较，并记录结果摘要。出现任何差异即拒用。验证阶段额外用 BGR 解码再转换 RGB 核对 266 张参考输出。
- 计时只覆盖已解码 RGB 的缩放。单图含分配、分派与等待，轮次结束后检查像素和摘要。每种方法预热 24 次。主线程固定在 8，双条带额外线程在 10，四条带额外线程在 10、9、11。8 与 9、10 与 11 各共享一个物理核。同机另有并行仿真作业，测量前后的一分钟平均负载从 {meta['meta']['load'][0]:.2f} 到 {meta['meta']['load_end'][0]:.2f}，未隔离其影响。核验与统计转至 12–15。
- 全场对每张图各跑一次，按六种排列轮换。其余固定样本按 A 整图、B 条带做 ABBA，重复轮次交替 BAAB。分别比较两条和四条，整图次数为两种比较的合计。每组节省量为同图整图耗时均值减条带耗时均值，正值表示较快。时间均为 ms，标准差按全部观测计算。原始表以 ns 存储。

## 单图固定核心

{single}

本次指定的四个逻辑核共享两个物理核。即使 P50 接近，差值也会随调度改变。全场结果保留所有尖峰。D1940 与 D799 两侧，以及其余样本的明细在耗时ms.csv。

## 线程池调度对照

在同一 CPU 范围内让系统选择线程位置，按原四工作线程池上限提交。仅后摄从提交到取出一张计时，双摄同时从提交到两张都取出计时。条带使用额外独立线程池，两条共用一个辅助线程，四条共用三个。三对图像各预热四轮，再做 24 轮 ABBA 与 BAAB，核对所有输出摘要。此处没有识别任务和解码并发。

{queue}

双摄同时缩放会竞争同一个辅助线程。上线前应按真实收包间隔测试单侧空闲时采用条带、双侧待处理时保持整图，保留逐侧结果、原始截止时刻和其他工作负载。此组只给出输入等价与局部耗时。没有新实拍、模型推理、权重改动或实机控制。
"""
    (out/'报告.md').write_text(doc)

if __name__=='__main__':run(Path(sys.argv[1]))
