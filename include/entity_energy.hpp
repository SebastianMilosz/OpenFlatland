#ifndef ENTITY_ENERGY_HPP_INCLUDED
#define ENTITY_ENERGY_HPP_INCLUDED

#include <physics_body.hpp>
#include <thrust/device_vector.h>

class EntityEnergy : public PhysicsBody
{
    CODEFRAME_META_CLASS_NAME( "EntityEnergy" );
    CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        EntityEnergy(codeframe::ObjectNode* parent);
        virtual ~EntityEnergy() = default;

        codeframe::Property<float> Energy;
        codeframe::Property<float> Metabolism;
        codeframe::Property<float> FullEnergy;
        codeframe::Property<float> PainGain;
        codeframe::Property<bool > Predator;
        codeframe::Property< thrust::host_vector<float> > EnergyVector;
        codeframe::Property< thrust::host_vector<float> > PainVector;  ///< Pain sense 0..1, hazard damage of the last step

        const thrust::host_vector<float>& GetConstPainVector() const { return m_painDataVector; }
              thrust::host_vector<float>& GetPainVector() { return m_painDataVector; }

        // Pain of the last step 0..1, for the withdrawal reflex
        float GetPain() const { return m_painDataVector[0U]; }

        const thrust::host_vector<float>& GetConstEnergyVector() const;
              thrust::host_vector<float>& GetEnergyVector();

        void synchronize( b2Body& body ) override;

        // Gives starting energy once per run to creatures that have none
        void Initialize(const float initialEnergy);
        bool IsInitialized() const { return m_initialized; }
        bool IsDepleted() const;

        // 0..1 of FullEnergy, used for the fill colour of the creature
        float GetFill() const;

        // Eating, counted for the life statistics
        void AddEnergy(const float energy);

        // Hazard or predator damage, not a meal. The energy really taken (not more than there is)
        float Drain(const float energy);

        // Energy taken from prey by a predator: gained, but not a meal
        void Absorb(const float energy);

        // Plant food (fruit, food points): a predator digests only a share of it
        void AddPlantFood(const float energy) { AddEnergy(energy * m_plantShare); }
        void SetPlantShare(const float share) { m_plantShare = share; }

        float GetPreyGained() const { return m_preyGained; }

        // Bitten by a predator: full pain this step, whatever the drain
        float Bite(const float energy) { m_bitten = true; return Drain(energy); }
        bool  WasBitten() const { return m_bitten; }

        uint32_t GetAgeSteps()     const { return m_ageSteps; }
        uint32_t GetMeals()        const { return m_meals; }
        float    GetEnergyGained() const { return m_energyGained; }
        float    GetDamageTaken()  const { return m_damageTaken; }

    private:
        static constexpr float PAIN_FULL = 12.0F; ///< Hazard damage per step sensed as full pain (level 3 hazard)

        thrust::host_vector<float> m_energyDataVector;
        thrust::host_vector<float> m_painDataVector;
        bool                       m_initialized;
        uint32_t                   m_ageSteps;
        uint32_t                   m_meals;
        float                      m_energyGained;
        float                      m_damageTaken;
        float                      m_preyGained = 0.0F;
        float                      m_plantShare = 1.0F;
        bool                       m_bitten     = false;
        float                      m_damageAtSync;   ///< Damage total at the last synchronize, for the pain sense
};

#endif // ENTITY_ENERGY_HPP_INCLUDED
