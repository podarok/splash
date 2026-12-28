#include "model/NemoChonk.hpp"

#include "model/PredictorAdapter.hpp"
#include "model/QwenTargetLoader.hpp"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace splash::model {
namespace {

constexpr uint32_t kStreams = NemoChonkLayout::kStreams;

metal::MetalBuffer readFactors(WeightFile &file, uint32_t count, std::string_view label) {
  return file.section(count * kFloat32Bytes, label);
}

ops::LayerNormWeights readLayerNorm(WeightFile &file, uint32_t width, std::string_view label) {
  const metal::MetalBuffer weight = file.section(width * kBFloat16Bytes, label);
  return {weight, file.section(width * kBFloat16Bytes, label)};
}

NemoChonkDeltaWeights readDeltaProduct(WeightFile &file, const BlockTargetFormat &format,
                                       const NemoChonkLayout &layout) {
  const ops::DeltaProductShape &shape = layout.deltaProduct;
  NemoChonkDeltaWeights delta;
  delta.inputProjection = format.fused(file, shape.packedWidth, layout.hiddenSize,
                                       {{"delta-qkvz", shape.channels() + shape.outputWidth()}, "delta-beta-alpha"});
  delta.inputProjection.bf16Inputs = true;
  delta.rule.convolution =
      file.section(uint64_t{shape.channels()} * kGdnConvolutionTaps * kBFloat16Bytes, "delta-convolution");
  delta.rule.decay = file.section(shape.heads * kFloat32Bytes, "delta-decay");
  delta.rule.timeBias = file.section(shape.heads * kFloat32Bytes, "delta-time-bias");
  delta.rule.norm = format.norm(file, shape.outputWidth(), "delta-norm");
  delta.outputProjection = format.projection(file, layout.hiddenSize, shape.outputWidth(), "delta-output");
  delta.outputProjection.bf16Inputs = true;
  return delta;
}

NemoChonkAttentionWeights readAttention(WeightFile &file, const BlockTargetFormat &format,
                                        const NemoChonkLayout &layout) {
  const uint32_t packedWidth = layout.attention().packedWidth();
  NemoChonkAttentionWeights attention;
  attention.inputProjection = format.fused(file, packedWidth, layout.hiddenSize, {{"attn-qkv", packedWidth}});
  attention.inputProjection.int8BySegment = true;
  attention.indexer.queryNorm = readLayerNorm(file, layout.hiddenSize, "indexer-query-norm");
  attention.indexer.query = readFloatSegment(file, "indexer-query");
  attention.indexer.key = readFloatSegment(file, "indexer-key");
  attention.indexer.keyNorm = readLayerNorm(file, layout.indexerHeadDimension, "indexer-key-norm");
  attention.indexer.headWeights = readFloatSegment(file, "indexer-head-weights");
  attention.outputProjection = format.projection(file, layout.hiddenSize, layout.attentionWidth, "attention-output");
  return attention;
}

// A block's image, in its order (NemoChonkGguf.cpp).
NemoChonkLayerWeights readLayer(WeightFile &file, const BlockTargetFormat &format, const NemoChonkLayout &layout,
                                const MoeExperts &experts, uint32_t block) {
  const uint32_t hidden = layout.hiddenSize, latent = layout.sizes.latentSize;
  const bool predicts = block >= layout.targetLayers();
  const auto factors = [&](uint32_t count, std::string_view label) {
    return predicts ? metal::MetalBuffer{} : readFactors(file, count, label);
  };
  NemoChonkLayerWeights layer;
  layer.mixerRead = factors(kStreams, "mixer-read");
  layer.mixerNorm = format.norm(file, hidden, "mixer-norm");
  if (layout.isFullAttentionLayer(block)) layer.mixer = readAttention(file, format, layout);
  else layer.mixer = readDeltaProduct(file, format, layout);
  layer.mixerWrite = factors(2 * kStreams, "mixer-write");
  const bool mixes = layout.mixes(block);
  if (!mixes && !layout.dense(block)) return layer;
  layer.ffnRead = factors(kStreams, "ffn-read");
  layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
  layer.ffnWrite = factors(2 * kStreams, "ffn-write");
  const uint32_t width = mixes ? layout.expertIntermediateSize : layout.intermediateSize;
  NemoChonkFfnWeights &ffn = layer.ffn.emplace();
  ffn.up = format.projection(file, width, hidden, "ffn-up");
  ffn.down = format.projection(file, hidden, width, "ffn-down");
  if (!mixes) return layer;
  NemoChonkMixtureWeights &mixture = layer.mixture.emplace();
  mixture.read = factors(kStreams, "mixture-read");
  mixture.norm = format.norm(file, hidden, "mixture-norm");
  mixture.latentDown = format.projection(file, latent, hidden, "latent-down");
  mixture.latentUp = format.projection(file, hidden, latent, "latent-up");
  mixture.latentDown.bf16Inputs = mixture.latentUp.bf16Inputs = true;
  mixture.routedNorm = format.norm(file, latent, "routed-norm");
  mixture.experts = readMoeBlock(file, layout, experts, layout.moeBlock(block));
  return layer;
}

// What the predictor's image holds after its layer.
NemoChonkPredictorWeights readPredictor(WeightFile &file, const BlockTargetFormat &format, uint32_t hidden) {
  NemoChonkPredictorWeights predictor;
  predictor.embeddingNorm = format.norm(file, hidden, "predictor-embedding-norm");
  predictor.readoutNorm = format.norm(file, hidden, "predictor-readout-norm");
  predictor.input = format.projection(file, hidden, 2 * hidden, "predictor-input");
  predictor.input.bf16Inputs = true;
  predictor.outputNorm = format.norm(file, hidden, "predictor-output-norm");
  return predictor;
}

} // namespace

void requireQwenLayout(const NemoChonkLayout &layout) {
  if (!layout.sizes.valid()) throw WeightStoreError("NemoChonk layout is inconsistent");
}

NemoChonkWeights loadTargetWeights(metal::MetalBackend &backend, NemoChonkLayout layout, const QwenTargetFiles &files) {
  return loadQwenTarget<NemoChonkWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        NemoChonkWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t block = 0; block < layout.layers; ++block) {
          WeightFile file = loader.layer(block);
          result.layers.push_back(readLayer(file, format, layout, experts, block));
          if (block >= layout.targetLayers()) result.predictor = readPredictor(file, format, layout.hiddenSize);
          result.files.push_back(file.finish());
        }
        readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.headRead = readFactors(file, kStreams, "head-read");
        });
        return result;
      });
}

namespace {

uint64_t adapterBytes(const NemoChonkLayout &layout, uint32_t rank) {
  return layout.vocabularySize + uint64_t{2} * rank * layout.hiddenSize * sizeof(float);
}

} // namespace

uint64_t predictorAdapterBytes(const NemoChonkLayout &layout, const std::filesystem::path &path) {
  return adapterBytes(layout, readPredictorAdapter(path, layout.vocabularySize, layout.hiddenSize).rank);
}

void attachPredictorAdapter(metal::MetalBackend &backend, NemoChonkWeights &weights,
                            const std::filesystem::path &path) {
  const NemoChonkLayout &layout = weights.layout;
  if (!weights.predictor) throw WeightStoreError("an MTP adapter corrects a model's own predictor alone");
  const PredictorAdapter adapter = readPredictorAdapter(path, layout.vocabularySize, layout.hiddenSize);
  const uint64_t baseline = backend.memoryStats().allocatedBytes, matrix = adapter.down.size() * sizeof(float);
  // The matrices first, whose floats need their alignment.
  const metal::MetalBuffer buffer =
      backend.allocateBuffer(adapterBytes(layout, adapter.rank), metal::BufferStorage::Shared, "mtp adapter");
  PredictorAdapterWeights &loaded = weights.predictor->adapter.emplace(
      backend.view(buffer, 2 * matrix, layout.vocabularySize), backend.view(buffer, 0, matrix),
      backend.view(buffer, matrix, matrix), adapter.rank);
  std::ranges::copy(adapter.down, static_cast<float *>(loaded.down.contents()));
  std::ranges::copy(adapter.up, static_cast<float *>(loaded.up.contents()));
  auto *const behind = static_cast<uint8_t *>(loaded.behind.contents());
  std::fill_n(behind, layout.vocabularySize, uint8_t{0});
  for (const uint32_t token : adapter.behind) behind[token] = 1;
  weights.actualAllocatedBytes += metal::allocationDelta(baseline, backend.memoryStats().allocatedBytes);
}

} // namespace splash::model
