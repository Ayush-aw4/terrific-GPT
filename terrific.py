import numpy as np
from torch.nn import Linear
import argparse
import json
import math
import os
import time

class EmbeddingLayer:
    def __init__(self,vocab_size,embedding_dim):
        self.embeddings = np.random.randn(vocab_size,embedding_dim)*0.02
        self.inputs = None

        self.grad_embeddings = np.zeros(self.embeddings.shape)

    def forward(self,inputs):
        self.inputs = inputs
        return self.embeddings[inputs]

    def backward(self, prev_grad):
        np.add.at(self.grad_embeddings, self.inputs, prev_grad)
        return None

    def get_params(self):
       return [("embeddings", self.embeddings, self.grad_embeddings)]

class Linear:
    def __init__(self, dim_in, dim_out, include_bias=True, init_std=0.02):
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.include_bias = include_bias

        self.weights = np.random.randn(dim_in, dim_out) * init_std
        self.grad_weights = np.zeros_like(self.weights)
        if include_bias:
            self.bias = np.zeros(dim_out)
            self.grad_bias = np.zeros(dim_out)
        else:
            self.bias = None
            self.grad_bias = None

        self.inputs = None
    def forward(self, inputs):
        self.inputs = inputs
        out = inputs @ self.weights
        if self.include_bias:
            out = out + self.bias
        return out

    def backward(self, prev_grad):
        x2d = self.inputs.reshape(-1, self.dim_in)
        g2d = prev_grad.reshape(-1, self.dim_out)

        self.grad_weights += x2d.T @ g2d
        if self.include_bias:
            self.grad_bias += g2d.sum(axis=0)

        return prev_grad @ self.weights.T

    def get_params(self):
        params = [("weights", self.weights, self.grad_weights)]
        if self.include_bias:
            params.append(("bias", self.bias, self.grad_bias))
        return params

class ReLU:
    def __init__(self):
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        return np.maximum(inputs, 0.0)

    def backward(self, prev_grad):
        return prev_grad * (self.inputs > 0)

    def get_params(self):
        return []

class LayerNorm:
    def __init__(self, dim, epsilon=1e-5):
        self.dim = dim
        self.epsilon = epsilon

        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.grad_gamma = np.zeros(dim)
        self.grad_beta = np.zeros(dim)

        self.x_hat = None
        self.std = None

    def forward(self, inputs):
        mean = np.mean(inputs, axis=-1, keepdims=True)
        mu = inputs - mean
        variance = np.mean(mu ** 2, axis=-1, keepdims=True)
        std = np.sqrt(variance + self.epsilon)
        x_hat = mu / std

        self.x_hat = x_hat
        self.std = std
        return self.gamma * x_hat + self.beta

    def backward(self, prev_grad):
        D = self.dim
        self.grad_gamma += (prev_grad * self.x_hat).reshape(-1, D).sum(axis=0)
        self.grad_beta += prev_grad.reshape(-1, D).sum(axis=0)

        d_xhat = prev_grad * self.gamma
        d_x = (
            d_xhat
            - np.mean(d_xhat, axis=-1, keepdims=True)
            - self.x_hat * np.mean(d_xhat * self.x_hat, axis=-1, keepdims=True)
        ) / self.std
        return d_x

    def get_params(self):
        return [("gamma", self.gamma, self.grad_gamma),
                ("beta", self.beta, self.grad_beta)]
    
class Softmax:
    def __init__(self):
        self.softmax_out = None

    def forward(self,inputs):
        max_logit = np.max(inputs,axis=-1,keepdims=True)

        softmax_out = np.exp(inputs - max_logit)/np.sum(np.exp(inputs - max_logit), axis=-1,keepdims=True)
        self.softmax_out = softmax_out

        return softmax_out

    def backward(self, prev_grad):
        s = self.softmax_out
        return s * (prev_grad - np.sum(prev_grad * s, axis=-1, keepdims=True))

    def get_params(self):
        return []

class CrossEntropyWithSoftmax:
    def __init__(self):
        self.lse = None
        self.logits_flat = None
        self.labels_flat = None

    def forward(self,logits,labels):
        assert len(logits.shape) == 3
        B,T,V = logits.shape

        logits_flat = np.reshape(logits,(B*T,V))
        labels_flat = np.reshape(labels,(B*T))

        max_float = np.max(logits_flat,axis=-1,keepdims=True)
        diff = logits_flat-max_float

        lse = max_float+ np.log(np.sum(np.exp(diff),axis=-1,keepdims=True))
        log_softmax = np.expand_dims(logits_flat[np.arange(B*T),labels_flat],aixs=-1)-lse

        self.lse = lse
        self.logits_flat = logits_flat
        self.labels_flat = labels_flat
        self.B = B
        self.T = T
        self.V = V

        return -np.sum(log_softmax)/logits_flat.shape[0]

    def backward(self):
        N = self.B * self.T
        probs = np.exp(self.logits_flat - self.lse)
        probs[np.arange(N), self.labels_flat] -= 1.0
        probs /= N
        return probs.reshape(self.B, self.T, self.V)

    def get_name(self):
        return "cross_entropy_with_softmax"

    def get_params(self):
        return []
    
class MultiHeadAttention:
    def __init__(self, dim_in, dim_out, n_heads, proj_init_std=0.02):
        assert dim_out % n_heads == 0, "dim_out must be divisible by n_heads"
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.n_heads = n_heads
        self.head_dim = dim_out // n_heads

        self.query_linear = Linear(dim_in, dim_out, include_bias=False)
        self.key_linear = Linear(dim_in, dim_out, include_bias=False)
        self.value_linear = Linear(dim_in, dim_out, include_bias=False)
        self.softmax = Softmax()
        self.final_projection = Linear(dim_out, dim_out, include_bias=False, init_std=proj_init_std)

        self.queries_matrix = None
        self.keys_matrix = None
        self.values_matrix = None
        self.attention_weights = None

    def forward(self, inputs, mask=None):
        B, T, D = inputs.shape
        H, hd = self.n_heads, self.head_dim

        queries = self.query_linear.forward(inputs)
        keys = self.key_linear.forward(inputs)
        values = self.value_linear.forward(inputs)

        queries = np.reshape(queries, (B, T, H, hd))
        keys = np.reshape(keys, (B, T, H, hd))
        values = np.reshape(values, (B, T, H, hd))

        queries = np.transpose(queries, axes=[0, 2, 1, 3])
        keys = np.transpose(keys, axes=[0, 2, 1, 3])
        values = np.transpose(values, axes=[0, 2, 1, 3])

        attention_scores = queries @ np.transpose(keys, axes=[0, 1, 3, 2])
        attention_scores = attention_scores / math.sqrt(hd)

        if mask is not None:
            attention_scores = attention_scores + mask

        attention_weights = self.softmax.forward(attention_scores)

        final_vector = attention_weights @ values

        final_vector = np.transpose(final_vector, axes=[0, 2, 1, 3])
        final_vector = np.reshape(final_vector, (B, T, self.dim_out))
        final_vector = self.final_projection.forward(final_vector)

        self.queries_matrix = queries
        self.keys_matrix = keys
        self.values_matrix = values
        self.attention_weights = attention_weights

        return final_vector

    def backward(self, prev_grad):
        B, T, _ = prev_grad.shape
        H, hd = self.n_heads, self.head_dim

        d_concat = self.final_projection.backward(prev_grad)
        d_context = np.reshape(d_concat, (B, T, H, hd))
        d_context = np.transpose(d_context, axes=[0, 2, 1, 3])

        d_weights = d_context @ np.transpose(self.values_matrix, axes=[0, 1, 3, 2])
        d_values = np.transpose(self.attention_weights, axes=[0, 1, 3, 2]) @ d_context

        d_scores = self.softmax.backward(d_weights)
        d_scores = d_scores / math.sqrt(hd)

        d_queries = d_scores @ self.keys_matrix
        d_keys = np.transpose(d_scores, axes=[0, 1, 3, 2]) @ self.queries_matrix

        def merge(x):
            return np.reshape(np.transpose(x, axes=[0, 2, 1, 3]), (B, T, self.dim_out))

        d_inputs = (
            self.query_linear.backward(merge(d_queries))
            + self.key_linear.backward(merge(d_keys))
            + self.value_linear.backward(merge(d_values))
        )
        return d_inputs

    def get_params(self):
        params = []
        for name, layer in [("query", self.query_linear), ("key", self.key_linear),
                            ("value", self.value_linear), ("proj", self.final_projection)]:
            for pname, p, g in layer.get_params():
                params.append((f"{name}.{pname}", p, g))
        return params 


class FeedForward:
    def __init__(self, dim, hidden_mult=4, proj_init_std=0.02):
        self.linear1 = Linear(dim, hidden_mult * dim, include_bias=True)
        self.relu = ReLU()
        self.linear2 = Linear(hidden_mult * dim, dim, include_bias=True, init_std=proj_init_std)

    def forward(self, inputs):
        return self.linear2.forward(self.relu.forward(self.linear1.forward(inputs)))

    def backward(self, prev_grad):
        return self.linear1.backward(self.relu.backward(self.linear2.backward(prev_grad)))

    def get_params(self):
        params = []
        for name, layer in [("linear1", self.linear1), ("linear2", self.linear2)]:
            for pname, p, g in layer.get_params():
                params.append((f"{name}.{pname}", p, g))
        return params