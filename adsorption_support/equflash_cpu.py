"""Use cuEquivariance's native indexed CPU operation with unchanged weights."""

import types


def indexed_convolution(polynomial):
    # GGNN's GPU wrapper reads CUDA-only buffer metadata before installing
    # this indexed operation. The public SegmentedPolynomial CPU API already
    # implements the same gather/evaluate/scatter contract without that data.
    original = polynomial.forward

    def forward(self, node_features, edge_attributes, weights, edge_index):
        sender, receiver = edge_index[1], edge_index[0]
        # GPU graph builders use int32; the native CPU scatter requires int64.
        if hasattr(sender, "long"):
            sender, receiver = sender.long(), receiver.long()
        return original([weights, node_features, edge_attributes], {1: sender},
                        {0: node_features}, {0: receiver})[0]

    polynomial.forward = types.MethodType(forward, polynomial)
    return polynomial
