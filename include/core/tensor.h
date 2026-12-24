#ifndef TENSOR_H
#define TENSOR_H


#include <vector>
#include <cstddef>

class Tensor{
private:
    std::vector<int>shape;
    std::vector<std::size_t>strides;
    std::vector<float>data;
    std::size_t getOffset(const std::vector<int>& indices) const;
    template <typename Operation>
    Tensor broadcastBinary(const Tensor& other, Operation op) const;
public:
    Tensor(const std::vector<int>&shape);
    const std::vector<int>& getShape() const;
    int getRank() const;
    std::size_t getSize() const;
    const std::vector<std::size_t>&getStrides() const;
    float& operator()(const std::vector<int>&indices);
    const float& operator()(const std::vector<int>&indices) const;
    Tensor operator+(const Tensor& other)const;
    Tensor operator-(const Tensor& other)const;
    Tensor operator*(float scalar) const;
    bool operator==(const Tensor& other) const;
    bool operator!=(const Tensor& other) const;
    Tensor hadamard(const Tensor& other) const;
    Tensor matmul(const Tensor& other) const;
    Tensor transpose() const;
    void print() const;
    void fill(float value);
    

    bool allClose(const Tensor& reference, float rtol=1e-4f, float atol=1e-5f) const;

    float* getData();
    const float* getData() const;

};

#endif