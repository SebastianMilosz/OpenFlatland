#ifndef NEURAL_POPULATION_HPP_INCLUDED
#define NEURAL_POPULATION_HPP_INCLUDED

#include <snn/snn_api.h>

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

/*****************************************************************************/
/**
  * @brief All creature brains of the sandbox in SNN core populations
  *
  * Networks of the same shape share a population (pool) and are stepped
  * together in one batched call. A pool has a fixed number of slots, a new
  * pool is added when all are taken. Order of a simulation step:
  *   1. every network reads the outputs of the step started last time (parallel)
  *   2. every network writes its inputs and reward to its slot (parallel)
  *   3. StepAsync() starts the step of all pools on a background thread
  * The CPU work until the next simulation step (physics, senses, life) runs
  * while the brains are computed, so the muscles act one step after the
  * senses. Every method touching a brain waits for the background step first.
  * Slots not written in a step are inactive, they keep their state frozen.
 **
******************************************************************************/
class NeuralPopulation
{
    public:
        struct Shape
        {
            uint32_t width    = 0U;
            uint32_t height   = 0U;
            uint32_t synapses = 0U;
            uint32_t inputs   = 0U;
            uint32_t outputs  = 0U;

            bool operator==(const Shape& other) const
            {
                return (width == other.width) && (height == other.height) && (synapses == other.synapses) &&
                       (inputs == other.inputs) && (outputs == other.outputs);
            }
        };

        struct Pool;

        struct Slot
        {
            Pool*    pool  = nullptr;
            uint32_t index = 0U;

            bool IsValid() const { return pool != nullptr; }
        };

        // Lives until the process ends, creatures may be destroyed late during shutdown
        static NeuralPopulation& Instance();

        const SnnApi& Api() const { return *m_api; }

        // Backend the brains run on, for the user interface
        enum class BackendState
        {
            NONE,         ///< Core not available, creatures do not think
            GPU,          ///< CUDA backend
            CPU,          ///< CPU backend, no CUDA library or no GPU
            CPU_OUTDATED  ///< CPU backend, the CUDA library is from other core sources or version
        };

        BackendState GetBackendState() const;
        const char*  GetBackendName() const;

        // Fresh empty network in a pool of the shape, thread safe. Invalid slot on error
        Slot Acquire(const Shape& shape, const std::vector<SnnPortDesc>& ports);

        // Child slot for inheritance: the parent pool when it has room, thread safe
        Slot AcquireNear(const Slot& parent);

        void Release(Slot& slot);

        // Child brain from the parent slot, mutated (any pools of the same shape)
        bool Inherit(const Slot& child, const Slot& parent, float weightNoise, float clearChance,
                     float innateRetain, float innateTransfer);

        bool SetParams(const Slot& slot, const SnnModelParams& params);

        // Step buffers of a slot, each network touches only its own rows
        float*       Inputs(const Slot& slot);
        float&       Reward(const Slot& slot);
        const float* Outputs(const Slot& slot) const;
        void         MarkStepped(const Slot& slot);

        bool ReadState(const Slot& slot, SnnStateField field, void* buffer, size_t bufferSize) const;
        bool WriteState(const Slot& slot, SnnStateField field, const void* buffer, size_t bufferSize);

        // All pools in the background, returns at once. Threads in the core only at
        // higher simulation speeds (idle threads busy wait)
        void StepAsync(bool parallel);

        // Background step finished, every method touching a brain calls it itself
        void WaitStep() const;

        const Shape& GetShape(const Slot& slot) const;

        // Brain files (.snnb) -------------------------------------------------
        using Provenance = std::vector< std::pair<std::string, std::string> >;

        enum class ApplyResult
        {
            APPLIED,         ///< File state is in the slot
            SHAPE_MISMATCH,  ///< File is valid, the slot shape differs (see LoadBrainToHost)
            FAILED           ///< Missing or broken file, logged
        };

        // Brain of a file in host arrays, any shape
        struct HostBrain
        {
            uint32_t              neurons  = 0U;
            uint32_t              synapses = 0U;
            std::vector<int32_t>  source;
            std::vector<uint8_t>  delay;
            std::vector<float>    weight;
            std::vector<float>    stability;   ///< Learned bond
            std::vector<float>    innate;      ///< Inherited bond
            std::vector<float>    threshold;
            std::vector<float>    level;
            std::vector<uint64_t> history;
        };

        // Folder of the sandbox brain files, set by the application before loading
        void               SetBrainDirectory(const std::string& directory) { m_brainDirectory = directory; }
        const std::string& GetBrainDirectory() const { return m_brainDirectory; }

        ApplyResult ApplyBrainFile(const Slot& slot, const std::string& path);
        bool        LoadBrainToHost(const std::string& path, HostBrain& brain);
        bool        SaveBrainFile(const Slot& slot, const std::string& path, bool withState, const Provenance& provenance);

    private:
        static constexpr uint32_t POOL_CAPACITY     = 64U;
        static constexpr float    GROWTH_REACH      = 6.0F;   ///< New synapses up to this distance [cells], the growth gradient makes far ones rare
        static constexpr uint64_t PARALLEL_SYNAPSES = 2000000U;  ///< From here all threads at any speed

        NeuralPopulation();
        ~NeuralPopulation() = default;

        Pool* CreatePool(const Shape& shape, const std::vector<SnnPortDesc>& ports);
        Slot  TakeSlot(Pool& pool);
        void  LogError(const char* what) const;
        void  RunStep(bool parallel);
        void  StepWorker();

        const SnnApi*                      m_api;
        SnnContext*                        m_context;
        std::vector< std::unique_ptr<Pool> > m_pools;
        std::mutex                         m_mutex;
        std::string                        m_brainDirectory;

        // Background step: a worker thread for the life of the program (the instance
        // is never destroyed, the thread is never joined)
        std::thread                        m_stepThread;
        mutable std::mutex                 m_stepMutex;
        std::condition_variable            m_stepStart;
        mutable std::condition_variable    m_stepDone;
        std::atomic<bool>                  m_stepBusy{false};
        bool                               m_stepRequested = false;
        bool                               m_stepParallel  = false;
};

/*****************************************************************************/
/**
  * @brief One core population and its step buffers
 **
******************************************************************************/
struct NeuralPopulation::Pool
{
    Shape                shape;
    SnnPopulation*       population = nullptr;
    std::vector<uint8_t> used;      ///< Slot owned by a network
    std::vector<uint8_t> stepped;   ///< Inputs written in this step
    std::vector<uint8_t> active;    ///< Active in the core
    std::vector<float>   inputs;
    std::vector<float>   rewards;
    std::vector<float>   outputs;
};

#endif // NEURAL_POPULATION_HPP_INCLUDED
