#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "mtmd-audio.h"
#include "mtmd-subcontext.h"
#include "mtmd-helper.h"
#include "mtmd-helper-impl.h"
#include "mtmd-image.h"
#include "mtmd-internal.h"
#include "models/models.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static std::string image_size_to_str(const mtmd_image_size & size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}

// pseudo-random pixels: s = s * 1103515245 + 12345 from s = 1, one byte (s >> 16) & 255 per channel
static mtmd_image_u8 make_test_image(const mtmd_image_size & size) {
    mtmd_image_u8 img;
    img.set_size(size, false);
    uint32_t s = 1;
    auto next = [&s]() {
        s = s * 1103515245u + 12345u;
        return static_cast<uint8_t>(s >> 16);
    };
    for (int y = 0; y < size.height; y++) {
        for (int x = 0; x < size.width; x++) {
            img.set_pixel(x, y, { next(), next(), next() });
        }
    }
    return img;
}

int main(int argc, char ** argv) {
    if ((argc != 3 && argc != 4) || std::strcmp(argv[1], "--marvin-mmproj") != 0) {
        std::cerr << "usage: " << argv[0] << " --marvin-mmproj <mmproj.gguf> [embeddings.bin]\n";
        return 1;
    }

    ggml_backend_load_all();

    try {
        const char * path = argv[2];
        const char * output_path = argc == 4 ? argv[3] : nullptr;

        std::ofstream dump;
        if (output_path) {
            dump.open(output_path, std::ios::binary);
            if (!dump) {
                throw std::runtime_error("could not open Marvin embedding output");
            }
        }
        const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        const auto models = mtmd_model_load(path, {}, ggml_backend_dev_buffer_type(cpu));
        if (!models.v || !models.v->hparams.is_marvin()) {
            throw std::runtime_error("expected a native Marvin vision model");
        }
        const auto & model = *models.v;
        mtmd_backends backends(nullptr, 2, model.max_nodes, nullptr, nullptr);
        mtmd_subcontext ctx(model, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
        std::unique_ptr<mtmd_image_preprocessor> preproc;
        if (model.proj_type == PROJECTOR_TYPE_MINICPMV4_7) {
            preproc = std::make_unique<mtmd_image_preprocessor_minicpmv>(&model);
        } else {
            preproc = std::make_unique<mtmd_image_preprocessor_lfm3vl>(&model);
        }
        for (const auto & size : std::vector<mtmd_image_size>{{64, 64}, {96, 32}, {32, 96}, {81, 30}}) {
            const auto images = preproc->preprocess(make_test_image(size));
            const auto & image = images.entries.at(0);
            const int patch_group = model.hparams.patch_size * 2;
            const int expected_tokens = (image.nx() / patch_group) * (image.ny() / patch_group);
            const int tokens = model.n_output_tokens(&image);
            const int width = model.n_mmproj_embd();
            std::vector<float> output(tokens * width);
            if (images.entries.size() != 1 || images.has_overview() || tokens != expected_tokens || tokens <= 0
                    || width != model.hparams.projection_dim || !ctx.encode_image(2, &image, output)
                    || !std::all_of(output.begin(), output.end(), [](float v) { return std::isfinite(v); })) {
                throw std::runtime_error("invalid Marvin output for " + image_size_to_str(size));
            }
            if (output_path && !dump.write(reinterpret_cast<const char *>(output.data()), output.size() * sizeof(float))) {
                throw std::runtime_error("could not write Marvin embedding output");
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
