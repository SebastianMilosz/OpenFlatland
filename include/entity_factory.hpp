#ifndef ENTITYFACTORY_HPP
#define ENTITYFACTORY_HPP

#include <sigslot.h>
#include <serializable_object_node.hpp>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>

#include <random>
#include <vector>

#include "world.hpp"
#include "entity.hpp"

class EntityFactory : public codeframe::ObjectContainer
{
        CODEFRAME_META_CLASS_NAME( "EntityFactory" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        EntityFactory( const std::string& name, ObjectNode* parent );
        virtual ~EntityFactory() = default;

        codeframe::Property<float> InitialEnergy;

        // Evolution
        codeframe::Property<bool>  Reproduction;
        codeframe::Property<float> ReproduceEnergy;
        codeframe::Property<float> MutationRate;
        codeframe::Property<int>   MinPopulation;
        codeframe::Property<int>   MaxPopulation;

        // Neuron grid of every brain, learned networks keep the bottom right corner when it changes
        codeframe::Property< codeframe::Point2D<unsigned int> > BrainSize;

        smart_ptr<Entity> Create( int x, int y, int z );

        // Removes the physics body before the object, used by every delete path
        using codeframe::ObjectContainer::Dispose;
        bool Dispose( smart_ptr<codeframe::ObjectNode> obj ) override;

        signal1< smart_ptr<Entity> > signalEntityAdd;
        signal1< smart_ptr<Entity> > signalEntityDel;
        signal1< codeframe::Point2D<int> > signalEntityDied; ///< Position [px], only for death by starvation

        // Creature owning the given shell, invalid when it is not in the factory (anymore)
        smart_ptr<Entity> Find( const EntityShell* shell );

        void CalculateNeuralNetworks();

        // Brain checkpoints of all creatures into the brain folder, before saving the
        // configuration. Files of creatures that are gone are removed
        void SaveBrains();

        // Clean brain with provenance for use outside the sandbox, path of the file or empty
        std::string ExportBrain( Entity& entity, const std::string& directory );
        std::string ExportBest( const std::string& directory );

        // Fast speeds: brain phases run in parallel even for a few creatures (see PHASES_PARALLEL_CREATURES)
        void SetParallel(const bool parallel) { m_parallel = parallel; }

        // Input and output phases of the brains run in parallel at every speed from this many creatures
        static constexpr int PHASES_PARALLEL_CREATURES = 8;

        // Start energy, death, reproduction and the extinction guard, once per step
        void UpdateLife();

        // One heritable value of a creature: how it mutates, its range and access
        struct Gene
        {
            enum class Mutation
            {
                SCALE,      ///< Multiplicative noise within minValue..maxValue (Mutate)
                ANGLE,      ///< Additive degrees, vision field of view (MutateGenome)
                NONE        ///< Not inherited yet, every creature has the default
            };

            const char* name;
            const char* group;          ///< "Brain", "Senses" or "Body"
            const char* description;
            float       minValue;
            float       maxValue;
            bool        logScale;       ///< Range over orders of magnitude, shown logarithmic
            Mutation    mutation;
            float     (*get)(Entity& entity);
            void      (*set)(Entity& entity, const float value);
        };

        // All genes, the same table drives the mutation and the genome panel
        static const std::vector<Gene>& Genes();

        // Energy gained plus a little for every step alive
        static float Fitness( Entity& entity );

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:
        static constexpr float WEIGHT_NOISE  = 0.05F; ///< Weight mutation at MutationRate 0.1, scaled with it
        static constexpr float CLEAR_CHANCE  = 0.02F; ///< Share of unconsolidated synapses cleared in a child

        void Reproduce();
        void GuardPopulation();
        void RememberIfFittest( smart_ptr<Entity> entity, const codeframe::Point2D<int>& position );

        smart_ptr<Entity> CreateChild( Entity& parent, const codeframe::Point2D<int>& position, const float energy );
        void              MutateGenome( Entity& child, Entity& parent );
        float             Mutate( const float value, const float minValue, const float maxValue );

        static codeframe::Point2D<int> PositionOf( Entity& entity );
        unsigned int                   ValidCount();

        bool               m_parallel = false;
        std::mt19937       m_generator;

        // Fittest creature so far, kept after death for the extinction guard
        smart_ptr<Entity>       m_fittest;
        float                   m_fittestFitness = -1.0F;
        codeframe::Point2D<int> m_fittestPosition;
};

#endif // ENTITYFACTORY_HPP
