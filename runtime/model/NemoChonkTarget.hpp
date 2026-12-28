#pragma once

// A block's writes wait for the next block's mix, which adds them to the streams and reads its mixer's input. In a
// mixture that mix also reads the router's, before the mixer, so that streamed experts load beside the mixer.

#include "model/NemoChonk.hpp"
#include "model/NemoChonkSteps.hpp"
#include "model/QwenTarget.hpp"
#include "ops/StreamMix.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

// Writes the predictor's outputs, bf16 [rows][hidden], as the head reads them (PredictorAdapter); `tokens` are those
// their rows read.
void addPredictorAdapter(metal::CommandGraph &graph, const PredictorAdapterWeights &adapter,
                         const metal::MetalBuffer &input, const metal::MetalBuffer &tokens,
                         const metal::MetalBuffer &output, uint32_t hidden, uint32_t rows);

class NemoChonkTarget final : public QwenTarget {
public:
  NemoChonkTarget(const NemoChonkWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                  const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addPrediction(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk, const kv::PageStorage &kv,
                     SpilledKvReads &spilled, metal::MetalBuffer tokens, uint32_t depth) override;
  // With a predictor the auxiliary state is a readout, which a fold copies.
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  // Moves each lane's accepted index keys together, as addKvPathCommit does its K/V.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;
  void addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                       const ops::LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                       const metal::MetalBuffer &paths) const override;

private:
  // QwenTarget::addPrefillLayers drives the members below.
  friend class QwenTarget;

  struct PrefillStep : QwenTarget::PrefillStep {
    NemoChonkScratch scratch{};
    ops::LaneTable indexTables{};
    uint32_t indexLayerBytes = 0;
    // The mixer's input rows, from the block's mix to its projection.
    ops::PreparedInput normalized{};
    // A pass of the predictor's block alone, and the tokens its rows read.
    bool predicts = false;
    metal::MetalBuffer readTokens{};
  };
  // A block's constants. One without an FFN keeps all that its mixer left.
  struct Factors final {
    ops::StreamFactors mixerRead{}, mixerKeep{}, mixerGain{};
    ops::StreamFactors ffnRead{}, ffnKeep{1.0F, 1.0F, 1.0F, 1.0F}, ffnGain{};
    ops::StreamFactors mixtureRead{};
  };
  [[nodiscard]] static Factors factors(const NemoChonkLayerWeights &layer);

  // The predictor's block has no streams: one that its sublayers add to is all it reads.
  [[nodiscard]] static Factors predictorFactors();

  [[nodiscard]] std::vector<PrefillStep> makeSteps(metal::CommandGraph &graph,
                                                   std::span<const QwenTargetPrefillChunk> chunks,
                                                   const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                   QwenPrefillLayers layers, ops::AneFfn *aneFfn) const;
  // The readout after the first `rows` retained rows of each path, or after all of them for 0, to each of `states`.
  void addReadoutCommit(metal::CommandGraph &graph, const metal::MetalBuffer &readouts,
                        const metal::MetalBuffer &paths, const metal::MetalBuffer &laneRows,
                        const ops::LaneTable &states, uint32_t rows) const;
  // The readout before each row of a decode step, to the scratch's ffnOutput.
  void addParentReadouts(PrefillStep &step, const metal::MetalBuffer &readouts) const;
  // The predictor's rows, from their `embeddings` and the readouts before them in the scratch's ffnOutput, to its
  // mixerOutput.
  void addPredictorInput(PrefillStep &step, const metal::MetalBuffer &embeddings) const;
  // Stores the K/V and the index key of the predictor's block for every row of a step whose readouts are `readouts`,
  // and a prompt's readouts that later rows read.
  void addPredictorContext(PrefillStep &step, const metal::MetalBuffer &readouts) const;

  [[nodiscard]] ops::StreamShape streamShape(const PrefillStep &step) const;
  // Stages a streamed table's rows, in a host step but where the tokens are there already.
  [[nodiscard]] ops::EmbeddingWeights tokenTable(metal::CommandGraph &graph, metal::MetalBuffer &tokens,
                                                 uint32_t rows, ops::StepKind step, bool written) const override;

  // Every stream starts as the embedding.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t block) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t block) const;
  // Whether a writing step's mixture runs beside its mixer: the projection scratch is then the mixer's alone.
  [[nodiscard]] bool pairsExperts(const PrefillStep &step, uint32_t block) const;
  // To the experts' input. Beside the mixer it need not fill the GPU, so it is not split over its inputs.
  [[nodiscard]] ops::LinearPlan latentDownPlan(const PrefillStep &step, uint32_t block) const;
  void addPrefillBeside(PrefillStep &step, uint32_t block) const;
  void addPrefillExperts(PrefillStep &step, uint32_t block) const;
  void addPrefillLayerEnd(PrefillStep &step, uint32_t block) const;
  // The readout, which drafts read past the last block.
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  // A mix with the writes of the block before `block`, without reads.
  [[nodiscard]] ops::StreamPass mixBefore(const PrefillStep &step, uint32_t block) const;
  void addMixer(PrefillStep &step, const NemoChonkDeltaWeights &mixer) const;
  void addMixer(PrefillStep &step, const NemoChonkAttentionWeights &mixer) const;
  void addMixerInput(PrefillStep &step, const ops::Projection &projection, const metal::MetalBuffer &packed) const;

  const NemoChonkWeights &weights_;
  NemoChonkSteps steps_;
  std::vector<Factors> factors_;
  ops::StreamFactors readout_{};
  bool pairsExperts_ = false;
};

} // namespace splash::model
