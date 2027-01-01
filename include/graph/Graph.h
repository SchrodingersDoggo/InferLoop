#ifndef GRAPH_H
#define GRAPH_H

#include "graph/Node.h"

class Graph{

private:
    std::vector<Node>nodes;
    std::vector<ValueId>inputIds;
    ValueId nextValueId=0;


public:
    ValueId addInput();
    ValueId addNode(OpType op, const std::vector<ValueId>& inputs);

    const std::vector<Node>& getNodes() const;
    const std::vector<ValueId>& getInputIds() const;
};



#endif