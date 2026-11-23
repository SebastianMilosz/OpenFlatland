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
        codeframe::Property< thrust::host_vector<float> > EnergyVector;

        const thrust::host_vector<float>& GetConstEnergyVector() const;
              thrust::host_vector<float>& GetEnergyVector();

        void synchronize( b2Body& body ) override;

        // Gives starting energy once per run to creatures that have none
        void Initialize(const float initialEnergy);
        bool IsInitialized() const { return m_initialized; }
        bool IsDepleted() const;

    private:
        thrust::host_vector<float> m_energyDataVector;
        bool                       m_initialized;
};

#endif // ENTITY_ENERGY_HPP_INCLUDED
