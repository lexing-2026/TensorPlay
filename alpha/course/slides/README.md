# 幻灯片

12 讲，每讲一份 PDF，LaTeX（Beamer）排版，16:9。PDF 可直接放映，源文件可改。

- 单讲 PDF：`pdf/L01.pdf` … `pdf/L12.pdf`
- 合订本：[TP301-slides.pdf](TP301-slides.pdf)，130 页，按讲次连续编排
- 源文件：`beamer/L01.tex` … `beamer/L12.tex`，共用版式 `beamer/common/theme.tex`

## 索引

| 讲 | 主题 | 页数 |
|---|---|---|
| [L01](pdf/L01.pdf) | 框架解剖 | 10 |
| [L02](pdf/L02.pdf) | 张量与形状 | 10 |
| [L03](pdf/L03.pdf) | 向量化 | 10 |
| [L04](pdf/L04.pdf) | 计算图与 VJP | 12 |
| [L05](pdf/L05.pdf) | 反向图算法 | 11 |
| [L06](pdf/L06.pdf) | 算子与数值稳定 | 11 |
| [L07](pdf/L07.pdf) | 层与初始化 | 11 |
| [L08](pdf/L08.pdf) | 损失与训练 | 11 |
| [L09](pdf/L09.pdf) | 优化器 | 11 |
| [L10](pdf/L10.pdf) | 卷积与 im2col | 12 |
| [L11](pdf/L11.pdf) | 模块化与序列化 | 11 |
| [L12](pdf/L12.pdf) | 工程化与走向生产 | 10 |

## 重新编译

需要 TeX Live（含 `ctex`、`metropolis`、`fira`）与 Noto CJK 字体：

```bash
cd alpha/course/slides/beamer
latexmk -xelatex L04.tex          # 生成 L04.pdf
latexmk -xelatex L*.tex           # 重新生成全部
```

合订本：

```bash
cd alpha/course/slides
pdfunite pdf/L*.pdf TP301-slides.pdf
```

版式在 `beamer/common/theme.tex` 里改：主色、字体、页脚、代码块样式。改版式只需重编一次全部。

## 设计约定

- 一页一个论点；推导留给[讲义](../notes/)，幻灯片只负责「讲什么」。
- 公式用 LaTeX 排，不用截图；代码用 `lstlisting`，只放结构，不放完整实现。
- 每讲结尾是检查题，不给答案。
- 第 1 页是封面，最后 1 页指到下一讲；页脚固定课程代号。
