#include <iostream>
#include "graph/GraphExecutor.h"

int main() {

    Graph graph;

    // Register external inputs
    ValueId x = graph.addInput();
    ValueId w = graph.addInput();
    ValueId b = graph.addInput();

    // Construct the computational graph
    ValueId z = graph.addNode(OpType::MatMul, {x, w});
    ValueId y = graph.addNode(OpType::Add, {z, b});
    ValueId output = graph.addNode(OpType::ReLU, {y});

    // Create actual tensors
    Tensor input({2, 2});
    Tensor weights({2, 2});
    Tensor bias({2});

    input({0, 0}) = 1;
    input({0, 1}) = 2;
    input({1, 0}) = -1;
    input({1, 1}) = 3;

    weights({0, 0}) = 2;
    weights({0, 1}) = -1;
    weights({1, 0}) = 1;
    weights({1, 1}) = 2;

    bias({0}) = -2;
    bias({1}) = -4;

    // Associate tensor IDs with actual tensors
    TensorMap inputs = {
        {x, input},
        {w, weights},
        {b, bias}
    };

    // Execute the entire graph
    GraphExecutor executor;

    Tensor result = executor.execute(graph, inputs, output);

    result.print();

    return 0;
}