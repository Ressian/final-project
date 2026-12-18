import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):#给定的
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1（给定）: Look up word vectors and add positions; [B,77,512]. (provided)
        #查词向量 + 加位置编码。输入的 tokens 是 [B,77] 的整数 ID，查 [49408,512] 的词表后变成 [B,77,512]，再加上 [77,512] 的位置编码。人话：把"句子编号"翻译成"每个 token 的 512 维向量"。

        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        for block in self.blocks:#把 [B,77,512] 的 token 送进 12 个 TransformerBlock，必须传 causal=True（文本不能看未来 token）
            x = block(x,causal=True)#过一遍注意力，causal控制只看左边那个位置的token信息
        #这里的block是写好了的transformer
        # Step 3（给定）: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        x = self.post_norm(x)#标准化归一化一边,就是除一遍模长

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        eot=np.argmax(tokens,axis=1)#在token数组找最大值，axis=1就是沿2号维度找里面的最大值（就是在77*512的77里面找最大值）
        #找的这个eot类似于图像塔里面的CLS矩阵，用来学习信息的
        #预处理把 EOT 放在句尾、因果注意力让它看全了前面所有词，信息自然汇聚到它那一行，只不过它恰好是最大 ID 所以用 argmax 好找而已。
        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        eot_add=[]
        for i in range(tokens.shape[0]):#把batch个矩阵的的eot矩阵拿出来堆一起
            eot_add.append(x[i,eot[i],:])#默认按照第一个维度进行堆叠
        eot_add=np.stack(eot_add,axis=0)#沿着第一行进行np的堆叠形成np的维度


        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.

        output = eot_add @ self.projection  # [B,512] @ [512,512] → [B,512]
        #把文本的512维搬到图文共用的512维空间，和图像塔对齐，这样两边点积才是余弦相似度。不转置——text_projection本身就是[ in, out]。
        #这里的projection和图片塔里的projection一样都是训练好的权重，用于彼此之间（图和文）的映射和对应

        # Step 7（给定）: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))#算每个向量的长度（模长）。

        # Step 8(给定): Clamp lengths below 1e-12 with boolean indexing. (provided)
        lengths[lengths < 1e-12] = 1e-12#防止向量全零时除零。

        # Step 9（给定）: Divide each vector by its length using broadcasting; [B,512]. (provided)
        return output / lengths#每个向量除以自己的长度，变成单位向量。这样和图像向量点积就是余弦相似度
