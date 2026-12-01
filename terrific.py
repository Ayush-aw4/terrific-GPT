import numpy as np

class EmbeddingLayer:
    def __init__(self,vocab_size,embedding_dim):
        self.embeddings = np.random.randn(vocab_size,embedding_dim)*0.02
        self.inputs = None

        self.grad_embeddings = np.zeros(self.embeddings.shape)

    def forward(self,inputs):
        self.inputs = inputs
        return self.embeddings[inputs]

    def backward(self, prev_grad):
        grad_embeddings = np.zeros(self.embeddings.shape)
        np.add.at(grad_embeddings,self.inputs,prev_grad)

        self.grad_embeddings += grad_embeddings
        return grad_embeddings

    def get_params(self):
        #later....

class Softmax:
    def __init__(self):
        self.softmax_out = None

    def forward(self,inputs):
        max_logit = np.max(inputs,axis=-1,keepdims=True)

        softmax_out = np.exp(inputs - max_logit)/np.sum(np.exp(inputs - max_logit), axis=-1,keepdims=True)
        self.softmax_out = softmax_out

        return softmax_out

    def backward(self,prev_grad):
        #later....

