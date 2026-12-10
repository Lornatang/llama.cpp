#pragma once

#include "mtmd-graph.h"

// Marvin appends its text-width projector to the native vision graph.
template <typename Base>
struct mtmd_graph_marvin : Base {
    using Base::Base;

    ggml_cgraph * build() override {
        ggml_cgraph * graph = Base::build();
        if (!this->model.marvin_projector.empty()) {
            ggml_tensor * output = ggml_graph_node(graph, -1);
            for (size_t i = 0; i < this->model.marvin_projector.size(); ++i) {
                const auto & [weight, bias] = this->model.marvin_projector[i];
                if (i > 0) {
                    output = ggml_gelu_erf(this->ctx0, output);
                }
                output = ggml_add(this->ctx0, this->build_mm(weight, output), bias);
            }
            ggml_build_forward_expand(graph, output);
        }
        return graph;
    }
};
