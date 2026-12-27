#ifndef ENVIRONMENT_FLORA_HPP_INCLUDED
#define ENVIRONMENT_FLORA_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>

#include <random>
#include <vector>

#include "plant.hpp"
#include "fruit.hpp"

class World;
class EnvironmentZones;
class EnergyPointsFactory;

/*****************************************************************************/
/**
  * @brief Living food: plants (stored) drop fruit (not stored) around them.
  *        Fruit rolls when pushed, is eaten on touch and rots. A rotting fruit
  *        nobody ate may grow into a new plant, plants grow old and die. Food
  *        patches so wander: grazed places die out, quiet places spread.
  *        A plant gives a limited number of fruit and grows none while a
  *        creature stands close: waiting at a plant does not pay.
  *        Fruit grows slower in winter where the seasons reach (EnergyPointsFactory)
 **
******************************************************************************/
class EnvironmentFlora : public codeframe::ObjectContainer
{
        CODEFRAME_META_CLASS_NAME( "EnvironmentFlora" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        struct Statistics
        {
            uint32_t plants      = 0U;
            uint32_t fruit       = 0U;  ///< Lying now
            uint32_t fruitEaten  = 0U;  ///< Since the start
            uint32_t fruitRotten = 0U;  ///< Since the start
            uint32_t sprouted    = 0U;  ///< New plants since the start, from fruit and the guard
            uint32_t withered    = 0U;  ///< Plants died of age since the start
        };

                 EnvironmentFlora( const std::string& name, ObjectNode* parent );
        virtual ~EnvironmentFlora() = default;

        codeframe::Property<bool > Enabled;
        codeframe::Property<float> FruitEnergy;
        codeframe::Property<float> FruitPeriod;
        codeframe::Property<int  > FruitMax;
        codeframe::Property<float> FruitRot;
        codeframe::Property<int  > FruitBudget;
        codeframe::Property<int  > TrampleRadius;
        codeframe::Property<float> FruitSpeed;
        codeframe::Property<int  > DropDistance;
        codeframe::Property<float> SeedChance;
        codeframe::Property<float> PlantLife;
        codeframe::Property<int  > PlantSpacing;
        codeframe::Property<int  > MinPlants;
        codeframe::Property<int  > MaxPlants;

        // Free places (World), meal value and places (zones), seasons (energy points)
        void SetSources( const World* world, const EnvironmentZones* zones, const EnergyPointsFactory* seasons );

        smart_ptr<Plant> CreatePlant( const codeframe::Point2D<int>& position );

        // Removes the physics body before the object, used by every delete path
        using codeframe::ObjectContainer::Dispose;
        bool Dispose( smart_ptr<codeframe::ObjectNode> obj ) override;

        // Once per step, after the world was synchronized
        void Update( const float stepTime );

        Statistics GetStatistics();

        // Nearest fruit within the radius [px], false when there is none
        bool NearestFruit( const float x, const float y, const float radius, sf::Vector2f& position ) const;

        signal1< smart_ptr<ConstElement> > signalElementAdd;
        signal1< smart_ptr<ConstElement> > signalElementDel;

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:
        struct FruitSlot
        {
            smart_ptr<Fruit> fruit;
            const Plant*     plant;   ///< Dropped by, address only, the plant may be gone
        };

        static constexpr int SPOT_TRIES = 8;
        static constexpr int GUARD_STEPS = 30; ///< Zone minimums are checked twice a second

        smart_ptr<Plant> GetPlant( const unsigned int index );
        float GrowthAt( const float x, const float y ) const;
        bool  PlaceForPlant( const float x, const float y, const bool overLimit = false );
        void  SowSeed( const float x, const float y );
        bool  DropFruit( const Plant& plant );
        void  RemoveFruit( const size_t index );
        void  GuardPlants();
        void  UpdatePlants( const float stepTime );
        void  UpdateFruit( const float stepTime );

        const World*               m_world   = nullptr;
        const EnvironmentZones*    m_zones   = nullptr;
        const EnergyPointsFactory* m_seasons = nullptr;
        std::vector<FruitSlot>     m_fruit;
        std::mt19937               m_generator;
        Statistics                 m_statistics;
        int                        m_guardCountdown = 0;
};

#endif // ENVIRONMENT_FLORA_HPP_INCLUDED
