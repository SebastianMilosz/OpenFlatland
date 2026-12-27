#ifndef ENERGY_POINTS_FACTORY_HPP_INCLUDED
#define ENERGY_POINTS_FACTORY_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>
#include <extpoint2d.hpp>

#include <random>

#include "const_element.hpp"
#include "energy_point.hpp"

class EnvironmentZones;

/*****************************************************************************/
/**
  * @brief Keeps energy points in the world: removes eaten ones and spawns
  *        new ones at random positions inside the spawn area
 **
******************************************************************************/
class EnergyPointsFactory : public codeframe::ObjectContainer
{
        CODEFRAME_META_CLASS_NAME( "EnergyPointsFactory" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 EnergyPointsFactory( const std::string& name, ObjectNode* parent );
        virtual ~EnergyPointsFactory() = default;

        codeframe::Property<bool                   > RandomSpawn;
        codeframe::Property<bool                   > SeedOnDeath;
        codeframe::Property<bool                   > SeedPermanent;
        codeframe::Property<int                    > MaxCount;
        codeframe::Property<float                  > SpawnChance;
        codeframe::Property< codeframe::Point2D<int> > AreaStart;
        codeframe::Property< codeframe::Point2D<int> > AreaEnd;
        codeframe::Property<float                  > InitialEnergy;
        codeframe::Property<float                  > MaxEnergy;
        codeframe::Property<float                  > GrowRate;
        codeframe::Property<float                  > SeasonPeriod;
        codeframe::Property<float                  > SeasonDepth;
        codeframe::Property<int                    > SeasonLevel;

        // Manually placed sources are permanent, randomly spawned ones are removed when eaten
        smart_ptr<EnergyPoint> CreatePoint( const codeframe::Point2D<int>& position, const bool permanent = true );

        // Removes the physics body before the object, used by every delete path
        using codeframe::ObjectContainer::Dispose;
        bool Dispose( smart_ptr<codeframe::ObjectNode> obj ) override;

        // Zones scale the meals and give the random spawn area, nullptr = no zones
        void SetZones( const EnvironmentZones* zones ) { m_zones = zones; }

        void Update();

        // Growth multiplier of the seasonal sources now, 1 summer .. 1 - SeasonDepth winter
        float GetSeasonFactor() const;

        // A starved creature leaves an energy source where it died
        void SeedFromDeath( codeframe::Point2D<int> position );

        signal1< smart_ptr<ConstElement> > signalElementAdd;
        signal1< smart_ptr<ConstElement> > signalElementDel;

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:
        void RemoveEaten();
        void UpdateFoodFactors();
        void Spawn();
        unsigned int ValidCount();

        std::mt19937             m_generator;
        const EnvironmentZones*  m_zones = nullptr;
        uint64_t                 m_seasonSteps = 0U;
        bool                     m_winter      = false;
};

#endif // ENERGY_POINTS_FACTORY_HPP_INCLUDED
