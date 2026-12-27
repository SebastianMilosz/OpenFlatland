#ifndef ENTITYGHOST_HPP
#define ENTITYGHOST_HPP

#include "entity_shell.hpp"
#include "artificial_neuron_engine.hpp"
#include "entity_scent.hpp"

class EntityGhost : public EntityShell
{
        CODEFRAME_META_CLASS_NAME( "EntityGhost" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
        EntityGhost( const std::string& name, int x, int y );
        virtual ~EntityGhost() = default;

        EntityGhost(const EntityGhost& other);
        EntityGhost& operator=(const EntityGhost& other);

        codeframe::Property<int> Generation; ///< 0 for creatures placed by hand, parent + 1 for children

        // Step phases around NeuralPopulation::Step
        void PrepareNeuralNetworks();

        // Pain multiplier of the creature factory, applied on top of the pain gain gene
        void SetPainScale(const float scale) { m_painScale = scale; }
        void FinishNeuralNetworks();

        ArtificialNeuronEngine& GetEngine() { return m_NeuronEngine; }
        EntityScent&            Scent() { return m_scent; }
    protected:
        ArtificialNeuronEngine m_NeuronEngine;
        EntityScent            m_scent; // after the engine, configurations load children by position

    private:
        static constexpr float REWARD_ENERGY_SCALE = 100.0F; // energy gain giving full reward
        static constexpr float HUNGRY              = 0.5F;   // share of the full energy: below it the food seeking is at full strength
        static constexpr float SATED               = 1.1F;   // share of the full energy: above it there is no food seeking

        float m_prevEnergy;
        bool  m_prevEnergyValid;
        float m_prevScent;
        float m_prevDamage;
        float m_painScale;
};

#endif // ENTITYGHOST_HPP
