#
# SPDX-FileCopyrightText: Copyright (c) 2021-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0#
"""Functions extending TensorFlow linear algebra operations"""

import tensorflow as tf

def inv_cholesky(tensor):
    r"""Inverse of the Cholesky decomposition of a matrix

    Given a batch of :math:`M \times M` Hermitian positive definite
    matrices :math:`\mathbf{A}`, this function computes
    :math:`\mathbf{L}^{-1}`, where :math:`\mathbf{L}` is
    the Cholesky decomposition, such that
    :math:`\mathbf{A}=\mathbf{L}\mathbf{L}^{\textsf{H}}`.

    Input
    -----
    tensor : [..., M, M], `tf.float` | `tf.complex`
        Input tensor of rank greater than one

    Output
    ------
    : [..., M, M], `tf.float` | `tf.complex`
        A tensor of the same shape and type as ``tensor`` containing
        the inverse of the Cholesky decomposition of its last two dimensions
    """
    l = tf.linalg.cholesky(tensor)
    rhs = tf.eye(num_rows=tf.shape(l)[-1],
                 batch_shape=tf.shape(l)[:-2],
                 dtype=l.dtype)
    return tf.linalg.triangular_solve(l, rhs, lower=True)

def matrix_pinv(tensor):
    r"""Computes the Moore–Penrose (or pseudo) inverse of a matrix

    Given a batch of :math:`M \times K` matrices :math:`\mathbf{A}`, the
    function returns :math:`\mathbf{A}^+`, such that:

    * :math:`\mathbf{A}^{+}\mathbf{A}=\mathbf{I}_K`, when
      :math:`rank(\mathbf{A})=K` (i.e., linearly independent columns),

    * :math:`\mathbf{A}\mathbf{A}^{+}=\mathbf{I}_M`, when
      :math:`rank(\mathbf{A})=M` (i.e., linearly independent rows).

    The two inner dimensions are assumed to correspond to the matrix rows
    and columns, respectively.

    Input
    -----
    tensor : [..., M, K], `tf.Tensor`
        Input tensor of rank greater than or equal to two

    Output
    ------
    : [..., M, K], `tf.Tensor`
        A tensor of the same shape and type as ``tensor`` containing
        the matrix pseudo inverse of its last two dimensions
    """
    def left_pinv():
        tensor_tensor_h = tf.matmul(tensor, tensor, adjoint_a=True)
        l = tf.linalg.cholesky(tensor_tensor_h)
        return tf.linalg.cholesky_solve(l, tf.linalg.adjoint(tensor))

    def right_pinv():
        tensor_tensor_h = tf.matmul(tensor, tensor, adjoint_b=True)
        l = tf.linalg.cholesky(tensor_tensor_h)
        pinv_t = tf.linalg.cholesky_solve(l, tensor)
        return tf.linalg.matrix_transpose(pinv_t, conjugate=True)

    rows = tf.shape(tensor)[-2]
    cols = tf.shape(tensor)[-1]
    return tf.cond(rows >= cols, left_pinv, right_pinv)

