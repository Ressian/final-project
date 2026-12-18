import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)#从project1来的图片编码
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T#转置后的文本矩阵

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        cosine=images@transposed#按要求得到这个，此前在project1的todo7就已经调用取模函数归一了，故这里直接矩阵乘法就得到了
        return cosine
        raise NotImplementedError("TODO-08 Step 2")

    def contrastive_loss(self, images, texts):
        #exp只是数学上的指数变换
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""#算图片文本或文本图片的交叉熵
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        #算两者的余弦相似度，因为约定好了(paired-batch)，所以B=N=M，所以调用similarity得到的[N,M]会变成[B,B]矩阵
        cosine=self.similarity(images, texts)

        # Step 2(给定): Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])
        #把学出来的参数取指数变正数，约等于100，控制分数放大的倍数
        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        logits = cosine * scale#相似度挤在 - 1~1分差太小，乘上学出来的logit_scale（约100）把差距放大，softmax才有区分度。

        # Step 4（给定）: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        #考两遍——第一遍行是图、列是文本，第二遍转置让行是文本、列是图，这样同一套代码能复用
        #因为图文检索本身是双向的——既要比"每张图找对文本"也要比"每段文本找对图"，只考一遍会偏科，对称地考两遍再平均才能把两个方向的对齐能力都训出来。
        losses = []
        for direction in (logits, logits.T):

            # Step 5（给定）: Subtract each row's maximum for numerical stability. (provided)
            #每行减自己的最大值，防 exp 溢出，且不改变 softmax 结果。
            row_max = direction.max(axis=1, keepdims=True)#保留二维形状好让每行广播相减
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            #每行所有选项的权重总和，就是 softmax 的分母，用来后续的归一化处理，这个exp是Softmax的标准流程，为了数据映射更加合理
            sum_weights = np.sum(np.exp(shifted), axis=1)
            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            #逐个 i 算出每行的损失——正确答案概率的负对数，人话是"别人总分比正确答案高多少"，越小越好
            #注意：这里有个细节，shift[i,i]其实就是正确答案，因为这里这个函数是在复现CLIP经验矩阵的训练过程，在训练过程中
            #B不是batch吗，每次传入B个文本和B个图像，而这B个文本图像是一一对应的，第i个文本描述的就是第i个图像
            #所以这里的shift[i,i]就是经过softmax和余弦相似度拟合计算的异化之后的正确答案，而我们就需要一一核对这个正确答案修正经验矩阵中不足之处

            row_losses=[]
            for i in range(sum_weights.shape[0]):
                row_losses.append(math.log(sum_weights[i])-shifted[i,i])


            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            #把 B 个样本的_loss 平均成一个数，代表这一个方向考得怎样
            losses.append(float(np.mean(row_losses)))
            #这里的losses是前面step4底下的那个


        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        #两个方向的损失再平均，返回一个普通标量，方便 test.py 用 math.isfinite 检查
        return float((losses[0]+losses[1])/2)

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
