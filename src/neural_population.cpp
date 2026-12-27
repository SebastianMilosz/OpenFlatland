#include "neural_population.hpp"
#include "neuron_column_model_s1.hpp"

#include <utilities/LoggerUtilities.h>

#include <algorithm>
#include <cstring>
#include <random>

#if defined(_WIN32)
    #include <windows.h>
#endif

/*****************************************************************************/
/**
  * @brief Created on first use, never destroyed: networks release their slots
  *        in destructors that may run after static objects are gone
 **
******************************************************************************/
NeuralPopulation& NeuralPopulation::Instance()
{
    static NeuralPopulation* instance = new NeuralPopulation();
    return *instance;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
NeuralPopulation::NeuralPopulation() :
    m_api(SnnGetApi(SNN_API_VERSION)),
    m_context(nullptr)
{
    SnnContextDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.structSize  = sizeof(SnnContextDesc);
    desc.backend     = SNN_BACKEND_AUTO;
    desc.deviceIndex = -1;
    desc.threadCount = 1U;
    desc.seed        = (static_cast<uint64_t>(std::random_device()()) << 32U) | std::random_device()();

    if ((m_api == nullptr) || (m_api->CreateContext(&desc, &m_context) != SNN_OK))
    {
        LOGGER( LOG_ERROR << "SNN core not available, creatures will not think" );
        m_context = nullptr;
    }
    else if (GetBackendState() == BackendState::CPU_OUTDATED)
    {
        LOGGER( LOG_WARNING << "SNN core backend: " << m_api->GetBackendName(m_context) << ", rebuild the snn_cuda target" );
    }
    else
    {
        LOGGER( LOG_INFO << "SNN core backend: " << m_api->GetBackendName(m_context) );
    }
}

/*****************************************************************************/
/**
  * @brief Outdated: the core refused the CUDA library, built from other sources
 **
******************************************************************************/
NeuralPopulation::BackendState NeuralPopulation::GetBackendState() const
{
    if (m_context == nullptr)
    {
        return BackendState::NONE;
    }

    if (m_api->GetBackend(m_context) == SNN_BACKEND_CUDA)
    {
        return BackendState::GPU;
    }

    if (std::strstr(m_api->GetBackendName(m_context), "is outdated") != nullptr)
    {
        return BackendState::CPU_OUTDATED;
    }

    return BackendState::CPU;
}

/*****************************************************************************/
/**
  * @brief Device name, for the CPU with the reason CUDA is not used
 **
******************************************************************************/
const char* NeuralPopulation::GetBackendName() const
{
    return (m_context != nullptr) ? m_api->GetBackendName(m_context) : "SNN core not available";
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void NeuralPopulation::LogError(const char* what) const
{
    LOGGER( LOG_ERROR << "SNN core: " << what << ": " << m_api->GetLastError(m_context) );
}

/*****************************************************************************/
/**
  * @brief New pool, called with the mutex held
 **
******************************************************************************/
NeuralPopulation::Pool* NeuralPopulation::CreatePool(const Shape& shape, const std::vector<SnnPortDesc>& ports)
{
    const uint32_t neurons = shape.width * shape.height;

    // Grid positions with spacing 1, as the viewer draws the network. Neuron types
    // follow the sandbox rule (columns from the right edge), not the core default
    std::vector<float>   positions(static_cast<size_t>(neurons) * 3U, 0.0F);
    std::vector<uint8_t> inhibitory(neurons, 0U);
    for (uint32_t n = 0U; n < neurons; n++)
    {
        positions[n * 3U + 0U] = static_cast<float>(n % shape.width);
        positions[n * 3U + 1U] = static_cast<float>(n / shape.width);
        inhibitory[n]          = NeuronModel::Column::Model_SNN::IsInhibitory(n, shape.width) ? 1U : 0U;
    }

    SnnShapeDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.structSize        = sizeof(SnnShapeDesc);
    desc.neuronCount       = neurons;
    desc.synapsesPerNeuron = shape.synapses;
    desc.positions         = positions.data();
    desc.inhibitory        = inhibitory.data();
    desc.ports             = ports.data();
    desc.portCount         = static_cast<uint32_t>(ports.size());
    desc.neighbourRadius   = GROWTH_REACH;

    const SnnModelParams params = SnnDefaultModelParams();
    std::unique_ptr<Pool> pool(new Pool());

    if (m_api->CreatePopulation(m_context, &desc, &params, POOL_CAPACITY, &pool->population) != SNN_OK)
    {
        LogError("cannot create a population");
        return nullptr;
    }

    pool->shape = shape;
    pool->used.assign(POOL_CAPACITY, 0U);
    pool->stepped.assign(POOL_CAPACITY, 0U);
    pool->active.assign(POOL_CAPACITY, 0U);
    pool->inputs.assign(static_cast<size_t>(POOL_CAPACITY) * shape.inputs, 0.0F);
    pool->rewards.assign(POOL_CAPACITY, 0.0F);
    pool->outputs.assign(static_cast<size_t>(POOL_CAPACITY) * shape.outputs, 0.0F);

    LOGGER( LOG_INFO << "SNN core: new population " << shape.width << "x" << shape.height << " neurons, "
                     << shape.synapses << " synapses, " << shape.inputs << " inputs, " << shape.outputs << " outputs" );

    m_pools.push_back(std::move(pool));
    return m_pools.back().get();
}

/*****************************************************************************/
/**
  * @brief First free slot of a pool as an empty network, mutex held
 **
******************************************************************************/
NeuralPopulation::Slot NeuralPopulation::TakeSlot(Pool& pool)
{
    Slot slot;

    for (uint32_t i = 0U; i < POOL_CAPACITY; i++)
    {
        if (pool.used[i] == 0U)
        {
            pool.used[i]    = 1U;
            pool.stepped[i] = 0U;
            pool.rewards[i] = 0.0F;
            (void)m_api->ResetSlot(pool.population, i);

            slot.pool  = &pool;
            slot.index = i;
            break;
        }
    }
    return slot;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
NeuralPopulation::Slot NeuralPopulation::Acquire(const Shape& shape, const std::vector<SnnPortDesc>& ports)
{
    WaitStep();

    std::lock_guard<std::mutex> lock(m_mutex);

    if (m_context == nullptr)
    {
        return Slot();
    }

    for (const auto& pool : m_pools)
    {
        if (pool->shape == shape)
        {
            const Slot slot = TakeSlot(*pool);
            if (slot.IsValid())
            {
                return slot;
            }
        }
    }

    Pool* pool = CreatePool(shape, ports);
    return (pool != nullptr) ? TakeSlot(*pool) : Slot();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
NeuralPopulation::Slot NeuralPopulation::AcquireNear(const Slot& parent)
{
    WaitStep();

    {
        std::lock_guard<std::mutex> lock(m_mutex);

        const Slot slot = TakeSlot(*parent.pool);
        if (slot.IsValid())
        {
            return slot;
        }
    }

    // Ports only matter for a new pool, the parent pool brain carries them
    std::vector<SnnPortDesc> ports;
    SnnBrain*                brain = nullptr;

    if (m_api->CaptureBrain(parent.pool->population, parent.index, 0, &brain) == SNN_OK)
    {
        for (uint32_t p = 0U; p < m_api->GetPortCount(brain); p++)
        {
            SnnPortDesc port;
            port.structSize = sizeof(SnnPortDesc);
            (void)m_api->GetPort(brain, p, &port);
            ports.push_back(port);
        }
        m_api->DestroyBrain(brain);
    }
    return Acquire(parent.pool->shape, ports);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void NeuralPopulation::Release(Slot& slot)
{
    WaitStep();

    if (slot.IsValid() == false)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(m_mutex);

    (void)m_api->SetSlotActive(slot.pool->population, slot.index, 0);
    slot.pool->used[slot.index]    = 0U;
    slot.pool->stepped[slot.index] = 0U;
    slot.pool->active[slot.index]  = 0U;
    slot = Slot();
}

/*****************************************************************************/
/**
  * @brief Same pool: core inheritance. Other pool: the parent brain is copied
  *        first, then mutated in place
 **
******************************************************************************/
bool NeuralPopulation::Inherit(const Slot& child, const Slot& parent, const float weightNoise, const float clearChance,
                               const float innateRetain, const float innateTransfer)
{
    WaitStep();

    if ((child.IsValid() == false) || (parent.IsValid() == false) || ((child.pool->shape == parent.pool->shape) == false))
    {
        return false;
    }

    SnnInheritDesc desc;
    desc.structSize     = sizeof(SnnInheritDesc);
    desc.weightNoise    = weightNoise;
    desc.clearChance    = clearChance;
    desc.innateRetain   = innateRetain;
    desc.innateTransfer = innateTransfer;

    if (child.pool == parent.pool)
    {
        if (m_api->InheritSlot(child.pool->population, child.index, parent.index, &desc) != SNN_OK)
        {
            LogError("inheritance failed");
            return false;
        }
        return true;
    }

    SnnBrain* brain = nullptr;
    bool      done  = (m_api->CaptureBrain(parent.pool->population, parent.index, 0, &brain) == SNN_OK) &&
                      (m_api->ApplyBrain(child.pool->population, child.index, brain) == SNN_OK) &&
                      (m_api->InheritSlot(child.pool->population, child.index, child.index, &desc) == SNN_OK);
    m_api->DestroyBrain(brain);

    if (done == false)
    {
        LogError("inheritance between populations failed");
    }
    return done;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool NeuralPopulation::SetParams(const Slot& slot, const SnnModelParams& params)
{
    WaitStep();

    if (m_api->SetParams(slot.pool->population, slot.index, &params) != SNN_OK)
    {
        LogError("model parameters refused");
        return false;
    }
    return true;
}

float* NeuralPopulation::Inputs(const Slot& slot)
{
    WaitStep();

    return slot.pool->inputs.data() + static_cast<size_t>(slot.index) * slot.pool->shape.inputs;
}

float& NeuralPopulation::Reward(const Slot& slot)
{
    WaitStep();

    return slot.pool->rewards[slot.index];
}

const float* NeuralPopulation::Outputs(const Slot& slot) const
{
    WaitStep();

    return slot.pool->outputs.data() + static_cast<size_t>(slot.index) * slot.pool->shape.outputs;
}

void NeuralPopulation::MarkStepped(const Slot& slot)
{
    WaitStep();

    slot.pool->stepped[slot.index] = 1U;
}

const NeuralPopulation::Shape& NeuralPopulation::GetShape(const Slot& slot) const
{
    WaitStep();

    return slot.pool->shape;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool NeuralPopulation::ReadState(const Slot& slot, const SnnStateField field, void* buffer, const size_t bufferSize) const
{
    WaitStep();

    return m_api->ReadState(slot.pool->population, slot.index, field, buffer, bufferSize) == SNN_OK;
}

bool NeuralPopulation::WriteState(const Slot& slot, const SnnStateField field, const void* buffer, const size_t bufferSize)
{
    WaitStep();

    if (m_api->WriteState(slot.pool->population, slot.index, field, buffer, bufferSize) != SNN_OK)
    {
        LogError("state not accepted");
        return false;
    }
    return true;
}

/*****************************************************************************/
/**
  * @brief Starts the step of all pools on the worker thread and returns. The
  *        previous step is finished first, the worker starts on first use
 **
******************************************************************************/
void NeuralPopulation::StepAsync(const bool parallel)
{
    WaitStep();

    if (m_context == nullptr)
    {
        return;
    }

    if (m_stepThread.joinable() == false)
    {
        m_stepThread = std::thread(&NeuralPopulation::StepWorker, this);
    }

    {
        std::lock_guard<std::mutex> lock(m_stepMutex);
        m_stepParallel  = parallel;
        m_stepRequested = true;
        m_stepBusy.store(true, std::memory_order_release);
    }
    m_stepStart.notify_one();
}

/*****************************************************************************/
/**
  * @brief Returns when no step runs. Fast when idle: one atomic read, so it
  *        can be called by every brain access, from many threads
 **
******************************************************************************/
void NeuralPopulation::WaitStep() const
{
    if (m_stepBusy.load(std::memory_order_acquire) == false)
    {
        return;
    }

    std::unique_lock<std::mutex> lock(m_stepMutex);
    m_stepDone.wait(lock, [this]() { return m_stepBusy.load(std::memory_order_acquire) == false; });
}

/*****************************************************************************/
/**
  * @brief Worker thread: one step per request. Clearing busy after the step
  *        makes its outputs visible to the thread that waits
 **
******************************************************************************/
void NeuralPopulation::StepWorker()
{
#if defined(_WIN32)
    // It only feeds the GPU and waits, but it must not wait for a free core
    // while the senses run on all of them
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif

    for (;;)
    {
        bool parallel = false;

        {
            std::unique_lock<std::mutex> lock(m_stepMutex);
            m_stepStart.wait(lock, [this]() { return m_stepRequested; });
            m_stepRequested = false;
            parallel        = m_stepParallel;
        }

        RunStep(parallel);

        {
            std::lock_guard<std::mutex> lock(m_stepMutex);
            m_stepBusy.store(false, std::memory_order_release);
        }
        m_stepDone.notify_all();
    }
}

/*****************************************************************************/
/**
  * @brief One batched step of every pool (background thread). Slots without
  *        new inputs are frozen
 **
******************************************************************************/
void NeuralPopulation::RunStep(const bool parallel)
{
    if (m_context == nullptr)
    {
        return;
    }

    uint64_t synapses = 0U;

    for (const auto& pool : m_pools)
    {
        for (uint32_t i = 0U; i < POOL_CAPACITY; i++)
        {
            const uint8_t run = ((pool->used[i] != 0U) && (pool->stepped[i] != 0U)) ? 1U : 0U;

            if (run != pool->active[i])
            {
                (void)m_api->SetSlotActive(pool->population, i, run);
                pool->active[i] = run;
            }
            pool->stepped[i] = 0U;
            synapses += (run != 0U) ? (static_cast<uint64_t>(pool->shape.width) * pool->shape.height * pool->shape.synapses) : 0U;
        }
    }

    // Large brains need all threads even at 1x, the waiting threads are busy anyway
    (void)m_api->SetThreadCount(m_context, (parallel || (synapses >= PARALLEL_SYNAPSES)) ? 0U : 1U);

    for (const auto& pool : m_pools)
    {
        const bool any = std::any_of(pool->active.begin(), pool->active.end(), [](const uint8_t a) { return a != 0U; });

        if (any && (m_api->Step(pool->population, pool->inputs.data(), pool->rewards.data(), pool->outputs.data()) != SNN_OK))
        {
            LogError("step failed");
        }
    }

    // Pools nobody uses any more (all brains resized or dead) give their memory back
    std::lock_guard<std::mutex> lock(m_mutex);

    for (auto it = m_pools.begin(); it != m_pools.end();)
    {
        if (std::none_of((*it)->used.begin(), (*it)->used.end(), [](const uint8_t u) { return u != 0U; }))
        {
            LOGGER( LOG_INFO << "SNN core: population " << (*it)->shape.width << "x" << (*it)->shape.height << " released" );
            m_api->DestroyPopulation((*it)->population);
            it = m_pools.erase(it);
        }
        else
        {
            ++it;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Loads a brain file into a slot of the same shape
 **
******************************************************************************/
NeuralPopulation::ApplyResult NeuralPopulation::ApplyBrainFile(const Slot& slot, const std::string& path)
{
    WaitStep();

    SnnBrain* brain = nullptr;

    if (m_api->LoadBrain(m_context, path.c_str(), &brain) != SNN_OK)
    {
        LogError("brain file not loaded");
        return ApplyResult::FAILED;
    }

    const SnnStatus status = m_api->ApplyBrain(slot.pool->population, slot.index, brain);
    m_api->DestroyBrain(brain);

    if (status == SNN_ERROR_SHAPE_MISMATCH)
    {
        return ApplyResult::SHAPE_MISMATCH;
    }
    if (status != SNN_OK)
    {
        LogError("brain file not applied");
        return ApplyResult::FAILED;
    }
    return ApplyResult::APPLIED;
}

/*****************************************************************************/
/**
  * @brief Any brain file into host arrays, through a temporary population of one
 **
******************************************************************************/
bool NeuralPopulation::LoadBrainToHost(const std::string& path, HostBrain& host)
{
    WaitStep();

    SnnBrain*      brain      = nullptr;
    SnnPopulation* population = nullptr;

    if ((m_api->LoadBrain(m_context, path.c_str(), &brain) != SNN_OK) ||
        (m_api->CreatePopulationFromBrain(m_context, brain, 1U, &population) != SNN_OK))
    {
        LogError("brain file not loaded");
        m_api->DestroyBrain(brain);
        return false;
    }
    m_api->DestroyBrain(brain);

    host.neurons  = m_api->GetNeuronCount(population);
    host.synapses = m_api->GetSynapsesPerNeuron(population);

    const size_t neurons  = host.neurons;
    const size_t synapses = neurons * host.synapses;

    host.source.resize(synapses);
    host.delay.resize(synapses);
    host.weight.resize(synapses);
    host.stability.resize(synapses);
    host.innate.resize(synapses);
    host.threshold.resize(neurons);
    host.level.resize(neurons);
    host.history.resize(neurons);

    const bool done = (m_api->ReadState(population, 0U, SNN_FIELD_SYN_SOURCE   , host.source.data()   , synapses * sizeof(int32_t))  == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_SYN_DELAY    , host.delay.data()    , synapses * sizeof(uint8_t))  == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_SYN_WEIGHT   , host.weight.data()   , synapses * sizeof(float))    == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_SYN_STABILITY, host.stability.data(), synapses * sizeof(float))    == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_SYN_INNATE   , host.innate.data()   , synapses * sizeof(float))    == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_THRESHOLD    , host.threshold.data(), neurons * sizeof(float))     == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_LEVEL        , host.level.data()    , neurons * sizeof(float))     == SNN_OK) &&
                      (m_api->ReadState(population, 0U, SNN_FIELD_SPIKE_HISTORY, host.history.data()  , neurons * sizeof(uint64_t)) == SNN_OK);

    m_api->DestroyPopulation(population);
    return done;
}

/*****************************************************************************/
/**
  * @brief Brain of a slot into a file. With state: sandbox checkpoint,
  *        without: clean export
 **
******************************************************************************/
bool NeuralPopulation::SaveBrainFile(const Slot& slot, const std::string& path, const bool withState, const Provenance& provenance)
{
    WaitStep();

    SnnBrain* brain = nullptr;

    if (m_api->CaptureBrain(slot.pool->population, slot.index, withState ? 1 : 0, &brain) != SNN_OK)
    {
        LogError("brain not captured");
        return false;
    }

    std::vector<SnnProvenanceEntry> entries;
    for (const auto& entry : provenance)
    {
        entries.push_back({ entry.first.c_str(), entry.second.c_str() });
    }

    const bool done = (m_api->SetProvenance(brain, entries.data(), static_cast<uint32_t>(entries.size())) == SNN_OK) &&
                      (m_api->SaveBrain(brain, path.c_str()) == SNN_OK);
    m_api->DestroyBrain(brain);

    if (done == false)
    {
        LogError("brain file not saved");
    }
    return done;
}
