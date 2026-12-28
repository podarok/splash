#include "model/NemoChonkTarget.hpp"

#include "metal/abi/Predictor.h"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/DeltaProduct.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"
#include "ops/TokenAttention.hpp"
#include "ops/TokenIndexer.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

constexpr uint32_t kStreams = NemoChonkLayout::kStreams;

// A read's, or a write's `part`: 0 for what it keeps, 1 for its gain.
ops::StreamFactors streamFactors(const metal::MetalBuffer &buffer, uint32_t part = 0) {
  if (!buffer.contents() || buffer.sizeBytes() < uint64_t{part + 1} * kStreams * sizeof(float))
    throw std::invalid_argument("NemoChonk's stream factors are not CPU-visible");
  ops::StreamFactors factors{};
  std::copy_n(static_cast<const float *>(buffer.contents()) + part * kStreams, kStreams, factors.begin());
  return factors;
}

} // namespace

NemoChonkTarget::NemoChonkTarget(const NemoChonkWeights &weights, const QwenTargetGeometry &geometry,
                                 metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                 uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(geometry_, backend, prefillChunks, weights.streamedTable ? weights.streamedTable->table().rowBytes : 0),
      readout_(streamFactors(weights.headRead)), pairsExperts_(geometry_.pairsExperts(operators)) {
  static_assert(NemoChonkLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights_.layers.size(),
                static_cast<size_t>(std::ranges::count_if(weights_.layers, [](const NemoChonkLayerWeights &layer) {
                  return std::holds_alternative<NemoChonkAttentionWeights>(layer.mixer);
                })));
  if (!ops::TokenAttention::compiles(weights_.layout.attention(), geometry_.kvLayout))
    throw std::invalid_argument("no token attention kernel for NemoChonk's heads and KV layout");
  requireDraftRows(DraftReads::MixerInputs, false);
  if (weights_.predictor.has_value() != (geometry_.predictorLayers == 1))
    throw std::invalid_argument("NemoChonk's predictor is not the one its layout states");
  for (uint32_t block = 0; block < weights_.layers.size(); ++block)
    factors_.push_back(block < geometry_.targetLayers() ? factors(weights_.layers[block]) : predictorFactors());
}

NemoChonkTarget::Factors NemoChonkTarget::predictorFactors() {
  constexpr ops::StreamFactors first{1.0F}, every{1.0F, 1.0F, 1.0F, 1.0F};
  return {.mixerRead = first, .mixerKeep = every, .mixerGain = every, .ffnRead = first, .ffnKeep = every,
          .ffnGain = every, .mixtureRead = first};
}

NemoChonkTarget::Factors NemoChonkTarget::factors(const NemoChonkLayerWeights &layer) {
  Factors result{.mixerRead = streamFactors(layer.mixerRead),
                 .mixerKeep = streamFactors(layer.mixerWrite),
                 .mixerGain = streamFactors(layer.mixerWrite, 1)};
  if (layer.ffn) {
    result.ffnRead = streamFactors(layer.ffnRead);
    result.ffnKeep = streamFactors(layer.ffnWrite);
    result.ffnGain = streamFactors(layer.ffnWrite, 1);
  }
  if (layer.mixture) result.mixtureRead = streamFactors(layer.mixture->read);
  return result;
}

QwenTargetScratchBytes NemoChonkTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

std::vector<metal::MetalBuffer> NemoChonkTarget::scratchBuffers() const { return steps_.buffers(); }

// The staged rows serve as a table of their own, so a token's values are computed exactly as from the whole one.
ops::EmbeddingWeights NemoChonkTarget::tokenTable(metal::CommandGraph &graph, metal::MetalBuffer &tokens,
                                                  uint32_t rows, ops::StepKind step, bool written) const {
  const ops::EmbeddingWeights &table = weights_.tokenEmbedding;
  if (!weights_.streamedTable) return table;
  const NemoChonkSteps::TokenRows staged = steps_.tokenRows(rows);
  const bool decode = step == ops::StepKind::Decode;
  const auto stage = [store = weights_.streamedTable, tokens, staged, rows, decode] {
    store->stage({static_cast<const uint32_t *>(tokens.contents()), rows},
                 {static_cast<uint8_t *>(staged.rows.contents()), staged.rows.sizeBytes()},
                 {static_cast<uint32_t *>(staged.slots.contents()), rows},
                 decode ? SparseRowUse::Decode : SparseRowUse::Prefill);
  };
  if (written) stage();
  else graph.host(stage, {}, decode ? metal::HostStepGpu::Awake : metal::HostStepGpu::Idle);
  tokens = staged.slots;
  return {rows, table.inputSize, ops::StoredRows(staged.rows, table.rows().formatId)};
}

std::vector<metal::MetalBuffer> NemoChonkTarget::addPrefill(metal::CommandGraph &graph,
                                                            std::span<const QwenTargetPrefillChunk> chunks,
                                                            const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                            QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = makeSteps(graph, chunks, kv, spilled, layers, aneFfn);
  const uint32_t target = geometry_.targetLayers();
  if (layers.end <= target) return addPrefillLayers(std::span(steps), *this, layers);
  // The rows end with the target's own blocks; the predictor's only stores what its passes attend.
  if (layers.first < target)
    static_cast<void>(addPrefillLayers(std::span(steps), *this, {layers.first, target, layers.lead}));
  std::vector<metal::MetalBuffer> outputs;
  for (PrefillStep &step : steps) {
    outputs.push_back(addPrefillEnd(step));
    addPredictorContext(step, outputs.back());
  }
  return outputs;
}

void NemoChonkTarget::addPrediction(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                    const kv::PageStorage &kv, SpilledKvReads &spilled, metal::MetalBuffer tokens,
                                    uint32_t depth) {
  const uint32_t target = geometry_.targetLayers(), lanes = chunk.rows, hidden = geometry_.hiddenSize;
  if (!weights_.predictor || !chunk.decode || chunk.decode->step.laneCap != 1)
    throw std::invalid_argument("a prediction is a decode step of one row a lane, by a predictor");
  const NemoChonkScratch scratch = steps_.verifyScratch();
  if (!depth) {
    auto *const layout = static_cast<ops::LaneRows *>(scratch.passLanes.contents());
    auto *const tree = static_cast<ops::TreeRow *>(scratch.passTree.contents());
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      layout[lane] = {lane, 1};
      tree[lane] = {1, SPLASH_TREE_ROOT, 0};
    }
  }
  QwenTargetDecodeBuffers decode = *chunk.decode;
  decode.tree = scratch.passTree;
  QwenTargetPrefillChunk pass = chunk;
  pass.buffers.laneRows = scratch.passLanes;
  pass.decode = &decode;
  std::vector<PrefillStep> steps = makeSteps(graph, std::span(&pass, 1), kv, spilled, {target, geometry_.layers}, nullptr);
  PrefillStep &step = steps.front();
  step.predicts = true;
  step.readTokens = tokens;
  const metal::MetalBuffer &embeddings = step.buffers.hidden[0];
  const ops::EmbeddingWeights table = tokenTable(graph, tokens, lanes, ops::StepKind::Decode, !depth);
  ops::Embedding::add(graph, std::move(tokens), table, embeddings, lanes);
  if (depth) {
    ops::RowCopy::add(graph, decode.finalHidden, {0, hidden}, scratch.ffnOutput, {0, hidden}, lanes, hidden);
  } else {
    addParentReadouts(step, decode.finalHidden);
  }
  addPredictorInput(step, embeddings);
  const auto [width, streams, element] = streamShape(step);
  ops::HyperConnection::addInit(graph, scratch.mixerOutput, scratch.streams,
                                {.hidden = width, .streams = streams, .streamElement = element}, lanes);
  static_cast<void>(addPrefillLayers(std::span(steps), *this, {target, geometry_.layers}));
}

void NemoChonkTarget::addParentReadouts(PrefillStep &step, const metal::MetalBuffer &readouts) const {
  const PredictorReadoutParams params{geometry_.hiddenSize, static_cast<uint32_t>(step.sequences.size())};
  step.graph.add("predictor_parent_readouts",
                 {readouts, step.decode->tree, step.buffers.laneRows, step.scratch.ffnOutput}, params,
                 {(params.hidden + 255) / 256, step.rows, 1}, {256, 1, 1});
  step.graph.addresses(step.auxiliary);
}

void NemoChonkTarget::addPredictorInput(PrefillStep &step, const metal::MetalBuffer &embeddings) const {
  const NemoChonkPredictorWeights &predictor = *weights_.predictor;
  const NemoChonkScratch &s = step.scratch;
  const uint32_t hidden = geometry_.hiddenSize, pair = 2 * hidden;
  // The streams hold nothing here, and more than a pair's values.
  static_assert(kStreams >= 2);
  const auto add = [&](const metal::MetalBuffer &rows, const ops::NormWeights &norm, uint32_t column) {
    ops::Normalization::addRms(step.graph, rows, norm, s.routerInput, hidden, step.rows);
    ops::RowCopy::add(step.graph, s.routerInput, {0, hidden}, s.streams, {0, pair, column}, step.rows, hidden);
  };
  add(embeddings, predictor.embeddingNorm, 0);
  add(s.ffnOutput, predictor.readoutNorm, hidden);
  linear(step).addProjection(step.graph, s.streams, predictor.input, s.mixerOutput, step.rows,
                             step.buffers.linearScratch);
}

// Position i holds token i and the readout of i - 1. Position 0 takes a zero readout, a cold lane's auxiliary state.
void NemoChonkTarget::addPredictorContext(PrefillStep &step, const metal::MetalBuffer &readouts) const {
  const NemoChonkScratch &s = step.scratch;
  const QwenTargetPrefillBuffers &b = step.buffers;
  const uint32_t hidden = geometry_.hiddenSize, layer = geometry_.kvLayout.attentionLayers - 1;
  const auto copy = [&](const metal::MetalBuffer &from, uint32_t row, const metal::MetalBuffer &to, uint32_t toRow,
                        uint32_t rows) {
    if (rows) ops::RowCopy::add(step.graph, from, {row, hidden}, to, {toRow, hidden}, rows, hidden);
  };
  metal::MetalBuffer embeddings = b.hidden[0];
  if (step.decode) {
    addParentReadouts(step, readouts);
  } else {
    // An image's rows are its placeholder token's here: the group's other rows lie over their embeddings by now.
    embeddings = s.mixerOutput;
    metal::MetalBuffer tokens = b.tokens;
    const ops::EmbeddingWeights table = tokenTable(step.graph, tokens, step.rows, ops::StepKind::Prefill, false);
    ops::Embedding::add(step.graph, std::move(tokens), table, embeddings, step.rows);
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      const uint32_t first = sequence.rowBegin;
      copy(sequence.auxiliaryIn, 0, s.ffnOutput, first, 1);
      copy(readouts, first, s.ffnOutput, first + 1, sequence.rows - 1);
      copy(readouts, first + sequence.rows - 1, sequence.auxiliaryOut, 0, 1);
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        copy(readouts, first + capture.row - 1, capture.auxiliary, 0, 1);
    }
  }
  addPredictorInput(step, embeddings);
  const NemoChonkLayerWeights &block = weights_.layers[geometry_.targetLayers()];
  const auto &mixer = std::get<NemoChonkAttentionWeights>(block.mixer);
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows = step.attentionRows(false);
  ops::Normalization::addRms(step.graph, s.mixerOutput, block.mixerNorm, s.routerInput, hidden, step.rows);
  ops::TokenIndexer::addProject(step.graph, s.routerInput, mixer.indexer,
                                {s.indexInput, s.queries, s.projected, s.scores},
                                {step.indexTables, layer * step.indexLayerBytes}, sequences, rows,
                                weights_.layout.indexer(), linear(step).floatPlan(step.rows, mixer.indexer.query));
  linear(step).addProjection(step.graph, s.routerInput, mixer.inputProjection, b.fullPacked, step.rows,
                             b.linearScratch);
  ops::TokenAttention::addStore(step.graph, b.fullPacked, step.kvLayers[layer], step.pageTables.front(), sequences,
                                rows, weights_.layout.attention(), geometry_.kvLayout);
}

std::vector<NemoChonkTarget::PrefillStep> NemoChonkTarget::makeSteps(metal::CommandGraph &graph,
                                                                     std::span<const QwenTargetPrefillChunk> chunks,
                                                                     const kv::PageStorage &kv,
                                                                     SpilledKvReads &spilled, QwenPrefillLayers layers,
                                                                     ops::AneFfn *aneFfn) const {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  if (pairsExperts_ && steps.front().decode) graph.overlap();
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    std::vector<metal::MetalBuffer> tables;
    for (const QwenTargetPrefillSequence &sequence : step.sequences) tables.push_back(sequence.indexTable);
    step.indexTables = ops::laneTable({tables});
    step.indexLayerBytes = kv.indexLayerBytes();
    step.scratch = step.decode ? steps_.verifyScratch() : steps_.prefillScratch(index, step.buffers.transient);
    step.ffn = {.input = step.scratch.latentInput,
                .output = step.scratch.routedOutput,
                .scratch = step.buffers.moe,
                .routerInput = step.scratch.routerInput};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  return steps;
}

ops::StreamShape NemoChonkTarget::streamShape(const PrefillStep &step) const {
  return {geometry_.hiddenSize, kStreams, NemoChonkSteps::streamElement(step.decode)};
}

void NemoChonkTarget::addPrefillBegin(PrefillStep &step) const {
  const auto [hidden, streams, element] = streamShape(step);
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams,
                                {.hidden = hidden, .streams = streams, .streamElement = element}, step.rows);
}

ops::StreamPass NemoChonkTarget::mixBefore(const PrefillStep &step, uint32_t block) const {
  ops::StreamPass pass;
  if (!block || (step.predicts && block == geometry_.targetLayers())) return pass;
  const Factors &before = factors_[block - 1];
  ops::StreamFactors mixerGain{};
  for (uint32_t s = 0; s < kStreams; ++s) {
    pass.keep[s] = static_cast<float>(double{before.ffnKeep[s]} * before.mixerKeep[s]);
    mixerGain[s] = static_cast<float>(double{before.ffnKeep[s]} * before.mixerGain[s]);
  }
  pass.writes.push_back({step.scratch.mixerOutput, mixerGain});
  if (weights_.layers[block - 1].ffn) pass.writes.push_back({step.scratch.ffnOutput, before.ffnGain});
  return pass;
}

void NemoChonkTarget::addPrefillLayer(PrefillStep &step, uint32_t block) const {
  const NemoChonkLayerWeights &layer = weights_.layers[block];
  const Factors &factors = factors_[block];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const NemoChonkScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const auto input = [&](const ops::Projection &projection) { return linear.plan(projection, step.rows).input(); };
  // The draft reads the readout of the rows it captures. Attention and a mixture take every row.
  planOutputRows(step, block,
                 layer.mixture || std::holds_alternative<NemoChonkAttentionWeights>(layer.mixer) ||
                     std::ranges::any_of(step.sequences, [](const QwenTargetPrefillSequence &sequence) {
                       return !sequence.captures.empty();
                     }));
  ops::StreamPass pass = mixBefore(step, block);
  // The mixer's projection finds its table only where nothing else is projected before it.
  const ops::LinearInput mixerInput =
      layer.mixture || !step.alone
          ? ops::LinearInput::Plain
          : std::visit([&](const auto &mixer) { return input(mixer.inputProjection); }, layer.mixer);
  pass.reads.push_back({factors.mixerRead, {layer.mixerNorm, b.normalized, b.linearScratch, mixerInput}});
  if (const auto &mixture = layer.mixture)
    pass.reads.push_back(
        {factors.mixtureRead, {mixture->norm, s.routerInput, b.linearScratch, input(mixture->latentDown)}});
  const std::array<ops::PreparedInput, 2> prepared =
      ops::StreamMix::add(step.graph, s.streams, pass, streamShape(step), step.rows);
  step.normalized = prepared[0];
  addDraftCapture(step, block, b.normalized);
  if (layer.mixture)
    linear.add(step.graph,
               {.input = s.routerInput, .output = s.latentInput, .scratch = b.linearScratch, .prepared = prepared[1]},
               layer.mixture->latentDown, latentDownPlan(step, block));
}

ops::LinearPlan NemoChonkTarget::latentDownPlan(const PrefillStep &step, uint32_t block) const {
  const ops::Projection &down = weights_.layers[block].mixture->latentDown;
  const ops::LinearPlan split = linear(step).plan(down, step.rows);
  if (!pairsExperts_ || !step.decode) return split;
  const ops::LinearPlan whole = ops::Linear::plan(split.workload(), {.tile = split.configuration().tile}, down);
  return whole.scratchSize() == ops::LinearScratchSize{} ? whole : split;
}

bool NemoChonkTarget::pairsExperts(const PrefillStep &step, uint32_t block) const {
  return pairsExperts_ && step.decode && moe(block) && !weights_.layers[block].mixture->latentDown.lora &&
         latentDownPlan(step, block).scratchSize() == ops::LinearScratchSize{};
}

const ops::BlockMoeWeights *NemoChonkTarget::moe(uint32_t block) const {
  const auto &mixture = weights_.layers[block].mixture;
  return mixture ? &mixture->experts : nullptr;
}

void NemoChonkTarget::addPrefillBeside(PrefillStep &step, uint32_t block) const {
  const NemoChonkLayerWeights &layer = weights_.layers[block];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const NemoChonkScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  std::visit([&](const auto &mixer) { addMixer(step, mixer); }, layer.mixer);
  // The mixer wrote its read rows alone, from row 0 on.
  const uint32_t rows = step.outputRows();
  const ops::StreamShape streams = streamShape(step);
  addReadGather(step, s.streams, s.streams, streams.hidden * streams.streams, streams.element);
  if (!layer.ffn) return;
  const ops::LinearPlan up = linear.plan(layer.ffn->up, rows, ops::LinearEpilogue::ClampedSquare);
  const Factors &factors = factors_[block];
  const bool coded = up.int8Input() != ops::LinearInput::Plain;
  const ops::StreamPass pass{
      .keep = factors.mixerKeep,
      .writes = {{s.mixerOutput, factors.mixerGain}},
      .reads = {{factors.ffnRead,
                 {layer.ffnNorm, b.normalized, b.linearScratch, coded ? up.int8Input() : up.input(), coded}}},
      .stores = false};
  const ops::PreparedInput normalized = ops::StreamMix::add(step.graph, s.streams, pass, streams, rows)[0];
  linear.add(step.graph,
             {.input = b.normalized, .output = b.denseIntermediate, .scratch = b.linearScratch, .prepared = normalized},
             layer.ffn->up, up);
  linear.addProjection(step.graph, b.denseIntermediate, layer.ffn->down, s.ffnOutput, rows, b.linearScratch);
}

void NemoChonkTarget::addPrefillExperts(PrefillStep &step, uint32_t block) const {
  ops::MoE::addRouted(step.graph, step.ffn, *moe(block), *step.moe);
}

void NemoChonkTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t block) const {
  const auto &mixture = weights_.layers[block].mixture;
  if (!mixture) return;
  const NemoChonkScratch &s = step.scratch;
  const ops::LinearScratch &scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::LinearPlan up = linear.plan(mixture->latentUp, step.rows, ops::LinearEpilogue::Residual);
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(step.graph, s.routedOutput, mixture->routedNorm, s.latentInput,
                                 geometry_.expertInputSize, step.rows, scratch, up.input());
  linear.add(step.graph,
             {.input = s.latentInput, .output = s.ffnOutput, .residual = s.ffnOutput, .scratch = scratch,
              .prepared = normalized},
             mixture->latentUp, up);
}

metal::MetalBuffer NemoChonkTarget::addPrefillEnd(PrefillStep &step) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers *d = step.decode;
  const metal::MetalBuffer output = d ? d->finalHidden : b.hidden[1];
  // An adapter's correction reaches the head alone: the next pass reads the output as it was.
  const PredictorAdapterWeights *adapter =
      step.predicts && weights_.predictor->adapter ? &*weights_.predictor->adapter : nullptr;
  ops::StreamPass pass = mixBefore(step, step.predicts ? geometry_.layers : geometry_.targetLayers());
  pass.reads.push_back({step.predicts ? ops::StreamFactors{1.0F} : readout_,
                        {step.predicts ? weights_.predictor->outputNorm : weights_.finalNorm, output, b.linearScratch,
                         d && !adapter ? linear(step).plan(vocabularyProjection(), step.rows).input()
                                       : ops::LinearInput::Plain}});
  ops::PreparedInput prepared =
      ops::StreamMix::add(step.graph, step.scratch.streams, pass, streamShape(step), step.outputRows())[0];
  addReadRows(step, output, output);
  addDraftCapture(step, geometry_.layers, output);
  metal::MetalBuffer read = output;
  if (adapter) {
    read = step.scratch.ffnOutput;
    prepared = {};
    addPredictorAdapter(step.graph, *adapter, output, step.readTokens, read, geometry_.hiddenSize, step.rows);
  }
  if (d) addHead(step.graph, linear(step), read, d->logits, step.rows, b.linearScratch, prepared, d->ranks);
  return output;
}

void addPredictorAdapter(metal::CommandGraph &graph, const PredictorAdapterWeights &adapter,
                         const metal::MetalBuffer &input, const metal::MetalBuffer &tokens,
                         const metal::MetalBuffer &output, uint32_t hidden, uint32_t rows) {
  if (hidden % 256 || hidden > 4096) throw std::invalid_argument("no adapter kernel for a predictor's width");
  graph.add("predictor_adapt", {input, tokens, adapter.behind, adapter.down, adapter.up, output},
            PredictorAdaptParams{hidden, adapter.rank}, {rows, 1, 1}, {256, 1, 1});
}

void NemoChonkTarget::addMixerInput(PrefillStep &step, const ops::Projection &projection,
                                    const metal::MetalBuffer &packed) const {
  const ops::Linear &linear = this->linear(step);
  linear.add(step.graph,
             {.input = step.buffers.normalized, .output = packed, .scratch = step.buffers.linearScratch,
              .prepared = std::exchange(step.normalized, {})},
             projection, linear.plan(projection, step.rows));
}

void NemoChonkTarget::addMixer(PrefillStep &step, const NemoChonkDeltaWeights &mixer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::DeltaProductShape shape = geometry_.deltaProduct;
  const GdnStateLayout &state = geometry_.stateLayout;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;
  addMixerInput(step, mixer.inputProjection, b.gdnPacked);
  const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, step.outputRows());
  ops::PreparedInput hidden;
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    hidden = ops::DeltaProduct::addDecode(step.graph,
                                          {.packed = b.gdnPacked,
                                           .states = d->gdnStates,
                                           .pendingPaths = d->gdnPendingPaths,
                                           .laneRows = b.laneRows,
                                           .tree = d->tree,
                                           .rows = step.rows,
                                           .laneCap = d->step.laneCap,
                                           .hidden = b.gdnHidden,
                                           .linearScratch = b.linearScratch},
                                          mixer.rule, shape, layer, state.strides(), outputPlan.input());
  } else {
    for (uint32_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const auto rows = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      const bool whole = step.readRows.empty();
      const uint32_t firstRead = whole ? 0 : sequence.rows - 1, output = whole ? sequence.rowBegin : index;
      ops::DeltaProduct::addPrefill(step.graph, backend_,
                                    {.packed = rows(b.gdnPacked, shape.packedWidth),
                                     .convolutionIn = sequence.convolutionIn[layer],
                                     .convolutionOut = sequence.convolutionOut[layer],
                                     .keyBlocks = b.gdnKeyRows,
                                     .outputs = rows(b.recurrent, shape.outputWidth()),
                                     .recurrentIn = sequence.recurrentIn[layer],
                                     .recurrentOut = sequence.recurrentOut[layer],
                                     .hidden = rowsOf<uint16_t>(b.gdnHidden, output, sequence.rows - firstRead,
                                                                shape.outputWidth()),
                                     .firstRead = firstRead},
                                    mixer.rule, shape, sequence.rows, state.format, recurrentCaptures(sequence, layer),
                                    state.cachedCodes, operators_.calibration().matmulLanes);
    }
  }
  linear.add(step.graph,
             {.input = b.gdnHidden, .output = step.scratch.mixerOutput, .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

// The selection comes first: a prompt chunk's lies over the attention's rows. A writing step's has memory of its own, so
// its graph, which alone overlaps, runs it beside the mixer's input and the store.
void NemoChonkTarget::addMixer(PrefillStep &step, const NemoChonkAttentionWeights &mixer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const NemoChonkScratch &s = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const ops::StepKind kind = step.decode ? ops::StepKind::Decode : ops::StepKind::Prefill;
  const uint32_t layer = step.attentionLayer++;
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows = step.attentionRows(false);
  const ops::TokenIndexerShape indexer = weights_.layout.indexer();
  const ops::TokenIndexerRows indexed{s.indexInput, s.queries, s.projected, s.scores};
  const ops::TokenIndex index{step.indexTables, layer * step.indexLayerBytes};
  const ops::TokenAttentionShape shape = weights_.layout.attention();
  const ops::LaneTable &pageTables = step.pageTables.front();
  step.graph.pair(
      [&] {
        ops::TokenIndexer::addProject(step.graph, b.normalized, mixer.indexer, indexed, index, sequences, rows,
                                      indexer, linear.floatPlan(step.rows, mixer.indexer.query));
        ops::TokenIndexer::addSelect(step.graph, indexed, index, s.positions, sequences, rows, indexer);
      },
      [&] {
        addMixerInput(step, mixer.inputProjection, b.fullPacked);
        ops::TokenAttention::addStore(step.graph, b.fullPacked, step.kvLayers[layer], pageTables, sequences, rows,
                                      shape, geometry_.kvLayout);
      });
  const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, step.rows);
  const ops::TokenAttentionBuffers buffers{.packed = b.fullPacked,
                                           .hidden = b.attentionHidden,
                                           .partials = b.attentionPartials,
                                           .statistics = b.attentionStatistics,
                                           .positions = s.positions,
                                           .scratch = b.linearScratch,
                                           .input = step.decode ? outputPlan.input() : ops::LinearInput::Plain};
  const ops::PreparedInput hidden =
      ops::TokenAttention::add(step.graph, buffers, step.kvLayers[layer], pageTables, sequences, rows, shape,
                               geometry_.kvLayout, kind, operators_.calibration().matmulLanes);
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = s.mixerOutput, .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

void NemoChonkTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                     const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  ops::TokenIndexer::addCommit(graph, ops::laneTable({buffers.indexTables}), buffers.indexLayerBytes,
                               geometry_.kvLayout.attentionLayers, buffers.positions, buffers.retainedRows);
  if (weights_.predictor)
    addReadoutCommit(graph, buffers.readouts, buffers.retainedRows, buffers.laneRows,
                     ops::laneTable({buffers.auxiliaryOut}), 0);
}

void NemoChonkTarget::addReadoutCommit(metal::CommandGraph &graph, const metal::MetalBuffer &readouts,
                                       const metal::MetalBuffer &paths, const metal::MetalBuffer &laneRows,
                                       const ops::LaneTable &states, uint32_t rows) const {
  const PredictorCommitParams params{geometry_.hiddenSize, rows};
  graph.add("predictor_commit_readouts", {readouts, paths, laneRows}, params,
            {(params.hidden + 255) / 256, states->size(), 1}, {256, 1, 1});
  graph.addresses(states, true);
}

void NemoChonkTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                   const ops::StepRows &) const {
  const GdnStateLayout &state = geometry_.stateLayout;
  if (weights_.predictor)
    addReadoutCommit(graph, buffers.readouts, buffers.retainedRows, buffers.laneRows,
                     ops::laneTable({std::span(&buffers.foldAuxiliary, 1)}), rows);
  ops::DeltaProduct::addFold(graph,
                             {std::move(buffers.state), std::move(buffers.gdnTape), std::move(buffers.retainedRows),
                              std::move(buffers.fold)},
                             geometry_.deltaProduct, state.layers, rows, state.strides(),
                             state.cachedRecurrentLayerBytes(), state.cachedCodes);
}

void NemoChonkTarget::addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions,
                                      uint32_t extentPages, const ops::LaneTable &pageTables,
                                      std::span<const uint32_t> committed, uint32_t laneRows,
                                      const metal::MetalBuffer &paths) const {
  ops::TokenAttention::addPathCommit(graph, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

QwenTargetGeometry qwenTargetGeometry(const NemoChonkWeights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.kvLayout = weights.layout.kvLayout();
  geometry.stateLayout = weights.layout.gdnStateLayout();
  std::vector<const ops::BlockMoeWeights *> experts;
  for (const NemoChonkLayerWeights &layer : weights.layers) {
    std::visit([&](const auto &mixer) { includeMixer(geometry, mixer); }, layer.mixer);
    if (layer.ffn) {
      geometry.include(layer.ffn->up);
      geometry.include(layer.ffn->down);
    }
    if (layer.mixture) {
      geometry.include(layer.mixture->latentDown);
      geometry.include(layer.mixture->latentUp);
      experts.push_back(&layer.mixture->experts);
    }
  }
  if (weights.predictor) geometry.include(weights.predictor->input);
  geometry.finish(experts, weights.logitsProjection);
  return geometry;
}

std::unique_ptr<QwenTarget> makeQwenTarget(const NemoChonkWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<NemoChonkTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const NemoChonkLayout &, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes) {
  return NemoChonkSteps::scratchBytes(geometry, prefillChunks, tableRowBytes);
}

// The cache holds the tokens a text repeats, which are most of a step's.
SparseRowStoreOptions streamedTableRows(const NemoChonkLayout &) {
  return {.prefetchRows = 4096, .stageRows = ExecutionLimits::prefillTokenBudget};
}

// A prompt's rows attend without partials.
ops::AttentionWorkspace qwenTargetAttentionWorkspace(const NemoChonkLayout &layout, const ops::ExecutionPlans &,
                                                     const QwenTargetGeometry &geometry, ops::StepKind step) {
  if (step == ops::StepKind::Prefill) return {};
  return ops::TokenAttention::stepWorkspace(layout.attention(), geometry.stepRows());
}

} // namespace splash::model
