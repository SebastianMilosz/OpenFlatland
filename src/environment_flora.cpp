#include "environment_flora.hpp"
#include "environment_zones.hpp"
#include "energy_points_factory.hpp"
#include "world.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentFlora::EnvironmentFlora( const std::string& name, ObjectNode* parent ) :
    ObjectContainer( name, parent ),
    Enabled     ( this, "Enabled"     , true  , cPropertyInfo().Kind( KIND_LOGIC  ).Description("Plants grow fruit, age and spread") ),
    FruitEnergy ( this, "FruitEnergy" , 250.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Energy of a fruit, multiplied by the food factor of its zone") ),
    FruitPeriod ( this, "FruitPeriod" , 25.0F , cPropertyInfo().Kind( KIND_REAL   ).Description("Seconds a plant needs for one fruit in summer, slower in winter") ),
    FruitMax    ( this, "FruitMax"    , 2     , cPropertyInfo().Kind( KIND_NUMBER ).Description("Fruit of one plant lying around at most") ),
    FruitRot    ( this, "FruitRot"    , 60.0F , cPropertyInfo().Kind( KIND_REAL   ).Description("Seconds until a fruit nobody ate rots") ),
    FruitBudget ( this, "FruitBudget" , 6     , cPropertyInfo().Kind( KIND_NUMBER ).Description("Fruit a plant gives in its life (0.5 .. 1.5 of it), then it withers: grazed places die out") ),
    TrampleRadius( this, "TrampleRadius", 25  , cPropertyInfo().Kind( KIND_NUMBER ).Description("A plant grows no fruit while a creature is closer than this [px], 0 = off") ),
    FruitSpeed  ( this, "FruitSpeed"  , 0.3F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Crawl speed of the fruit [m/s], it must be caught. Creatures run 2, critters flee 1.7. 0 = still") ),
    DropDistance( this, "DropDistance", 90    , cPropertyInfo().Kind( KIND_NUMBER ).Description("Distance [px] from the plant where its fruit fall") ),
    SeedChance  ( this, "SeedChance"  , 0.15F , cPropertyInfo().Kind( KIND_REAL   ).Description("Chance that a rotten fruit grows into a new plant") ),
    PlantLife   ( this, "PlantLife"   , 900.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Mean life of a plant [s], every plant lives 0.5 .. 1.5 of it") ),
    PlantSpacing( this, "PlantSpacing", 70    , cPropertyInfo().Kind( KIND_NUMBER ).Description("No new plant closer than this to another [px]") ),
    MinPlants   ( this, "MinPlants"   , 15    , cPropertyInfo().Kind( KIND_NUMBER ).Description("Below this, new plants grow at random places inside the zones") ),
    MaxPlants   ( this, "MaxPlants"   , 60    , cPropertyInfo().Kind( KIND_NUMBER ).Description("No new plant above this") ),
    m_generator( (uint32_t)std::chrono::system_clock::now().time_since_epoch().count() )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentFlora::SetSources( const World* world, const EnvironmentZones* zones, const EnergyPointsFactory* seasons )
{
    m_world   = world;
    m_zones   = zones;
    m_seasons = seasons;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<Plant> EnvironmentFlora::CreatePlant( const codeframe::Point2D<int>& position )
{
    smart_ptr<Plant> obj = smart_ptr<Plant>( new Plant( "plant", position ) );

    (void)InsertObject( obj );
    signalElementAdd.Emit( obj );

    m_statistics.sprouted++;
    return obj;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<Plant> EnvironmentFlora::GetPlant( const unsigned int index )
{
    return smart_dynamic_pointer_cast<Plant>( Get( index ) );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnvironmentFlora::Dispose( smart_ptr<codeframe::ObjectNode> obj )
{
    smart_ptr<ConstElement> element = smart_dynamic_pointer_cast<ConstElement>( obj );

    if (smart_ptr_isValid( element ))
    {
        signalElementDel.Emit( element );
    }

    return ObjectContainer::Dispose( obj );
}

/*****************************************************************************/
/**
  * @brief Season factor where the seasons reach (zone level up to SeasonLevel),
  *        1 deeper
 **
******************************************************************************/
float EnvironmentFlora::GrowthAt( const float x, const float y ) const
{
    if ((const EnergyPointsFactory*)nullptr == m_seasons)
    {
        return 1.0F;
    }

    const uint32_t level = ((const EnvironmentZones*)nullptr != m_zones) ? m_zones->ZoneOf( x, y ) : 0U;

    return ((int)level <= m_seasons->SeasonLevel.GetConstValue()) ? m_seasons->GetSeasonFactor() : 1.0F;
}

/*****************************************************************************/
/**
  * @brief A new plant at the place when there is room for it
 **
******************************************************************************/
bool EnvironmentFlora::PlaceForPlant( const float x, const float y, const bool overLimit )
{
    unsigned int plants  = 0U;
    const float  spacing = (float)std::max( (int)PlantSpacing, 0 );

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<Plant> plant = GetPlant( n );

        if (smart_ptr_isValid( plant ) == false)
        {
            continue;
        }

        plants++;

        const Point2D<int>& position = plant->Position.GetConstValue();
        const float dx = (float)position.X() - x;
        const float dy = (float)position.Y() - y;

        if ((dx * dx + dy * dy) < (spacing * spacing))
        {
            return false;
        }
    }

    if ((((int)plants >= (int)MaxPlants) && (overLimit == false)) ||
        (((const World*)nullptr != m_world) && (m_world->IsFree( x, y, Plant::RADIUS * 2.0F ) == false)))
    {
        return false;
    }

    (void)CreatePlant( Point2D<int>( (int)std::lround( x ), (int)std::lround( y ) ) );
    return true;
}

/*****************************************************************************/
/**
  * @brief Fruit falls at a free place around the plant and rolls on a little
 **
******************************************************************************/
bool EnvironmentFlora::DropFruit( const Plant& plant )
{
    static constexpr float TWO_PI     = 6.28318530718F;
    static constexpr float ROLL_SPEED = 0.8F; // m/s

    const Point2D<int>& center   = plant.Position.GetConstValue();
    const float         distance = (float)std::max( (int)DropDistance, (int)(Plant::RADIUS + Fruit::RADIUS) + 2 );

    std::uniform_real_distribution<float> angle( 0.0F, TWO_PI );
    std::uniform_real_distribution<float> reach( 0.6F, 1.0F );

    for (int n = 0; n < SPOT_TRIES; n++)
    {
        const float a = angle( m_generator );
        const float d = distance * reach( m_generator );
        const float x = (float)center.X() + d * std::cos( a );
        const float y = (float)center.Y() + d * std::sin( a );

        if (((const World*)nullptr != m_world) && (m_world->IsFree( x, y, Fruit::RADIUS + 1.0F ) == false))
        {
            continue;
        }

        smart_ptr<Fruit> fruit = smart_ptr<Fruit>( new Fruit( "fruit", Point2D<int>( (int)std::lround( x ), (int)std::lround( y ) ),
                                                              std::max( (float)FruitEnergy, 0.0F ), (float)FruitRot ) );
        fruit->SetHeading( a ); // crawls on the way it fell
        m_fruit.push_back( { fruit, &plant } );
        signalElementAdd.Emit( fruit );

        b2Body* body = fruit->GetDescriptor().Body;
        if ((b2Body*)nullptr != body)
        {
            body->SetLinearVelocity( b2Vec2( ROLL_SPEED * std::cos( a ), ROLL_SPEED * std::sin( a ) ) );
        }
        return true;
    }
    return false;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentFlora::RemoveFruit( const size_t index )
{
    signalElementDel.Emit( m_fruit[index].fruit );
    m_fruit[index] = m_fruit.back();
    m_fruit.pop_back();
}

/*****************************************************************************/
/**
  * @brief Below the minimum one plant per step at a random place in the zones.
  *        Every zone shape keeps its own minimum (ZoneShape Plants): food on
  *        the way further, also where nobody goes yet, also above MaxPlants
 **
******************************************************************************/
void EnvironmentFlora::GuardPlants()
{
    if (--m_guardCountdown > 0)
    {
        return;
    }
    m_guardCountdown = GUARD_STEPS;

    if ((const EnvironmentZones*)nullptr == m_zones)
    {
        return;
    }

    const uint32_t        shapes = m_zones->ShapeCount();
    std::vector<uint32_t> inShape( shapes, 0U );
    unsigned int          plants = 0U;

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<Plant> plant = GetPlant( n );

        if (smart_ptr_isValid( plant ) == false)
        {
            continue;
        }

        plants++;

        const Point2D<int>& position = plant->Position.GetConstValue();

        for (uint32_t s = 0U; s < shapes; s++)
        {
            if (m_zones->IsInShapeAt( s, (float)position.X(), (float)position.Y() ))
            {
                inShape[s]++;
            }
        }
    }

    Point2D<int> place;

    for (uint32_t s = 0U; s < shapes; s++)
    {
        const ZoneShape* shape = m_zones->ShapeAt( s );

        if (((const ZoneShape*)nullptr != shape) && ((int)inShape[s] < shape->Plants.GetConstValue()) &&
            m_zones->RandomPointInShapeAt( s, m_generator, place ) &&
            PlaceForPlant( (float)place.X(), (float)place.Y(), true ))
        {
            return; // one per step
        }
    }

    if (((int)plants < (int)MinPlants) && m_zones->RandomPointInside( m_generator, place ))
    {
        (void)PlaceForPlant( (float)place.X(), (float)place.Y() );
    }
}

/*****************************************************************************/
/**
  * @brief Plants age and die, ripe plants drop fruit up to their limit
 **
******************************************************************************/
void EnvironmentFlora::UpdatePlants( const float stepTime )
{
    std::unordered_map<const Plant*, int> lying;

    for (const FruitSlot& slot : m_fruit)
    {
        lying[slot.plant]++;
    }

    std::uniform_real_distribution<float> lifeSpread( 0.5F, 1.5F );

    // Iterate backward, Dispose erases from the container
    for (int n = (int)Count() - 1; n >= 0; n--)
    {
        smart_ptr<Plant> plant = GetPlant( (unsigned int)n );

        if (smart_ptr_isValid( plant ) == false)
        {
            continue;
        }

        if ((float)plant->Life <= 0.0F)
        {
            plant->Life = std::max( (float)PlantLife, 1.0F ) * lifeSpread( m_generator );

            std::uniform_real_distribution<float> ripeness( 0.0F, std::max( (float)FruitPeriod, 0.1F ) );
            plant->SetRipeness( ripeness( m_generator ) );
        }

        if ((int)plant->FruitLeft < 0)
        {
            plant->FruitLeft = std::max( (int)std::lround( (float)std::max( (int)FruitBudget, 1 ) * lifeSpread( m_generator ) ), 1 );
        }

        // Old age or the last fruit given: the plant withers
        if (plant->IsDead() || ((int)plant->FruitLeft == 0))
        {
            m_statistics.withered++;
            (void)Dispose( plant );
            continue;
        }

        const Point2D<int>& position = plant->Position.GetConstValue();

        // Trampled: no growth while a creature stands close, waiting at a plant gives nothing
        sf::Vector2f visitor;
        const bool   trampled = ((const World*)nullptr != m_world) && ((int)TrampleRadius > 0) &&
                                m_world->NearestCreature( (float)position.X(), (float)position.Y(), (float)(int)TrampleRadius, visitor );

        const float growth = trampled ? 0.0F : GrowthAt( (float)position.X(), (float)position.Y() );
        const bool  ripe   = plant->Grow( stepTime, growth, (float)FruitPeriod );

        if (ripe && (lying[smart_ptr_getRaw( plant )] < (int)FruitMax) && DropFruit( *plant ))
        {
            plant->FruitLeft = (int)plant->FruitLeft - 1;
        }
    }
}

/*****************************************************************************/
/**
  * @brief The seed of a rotten fruit is carried away (0.5 .. 1.5 of the plant
  *        spacing) and grows where there is room, in the same zone level only:
  *        plants do not jump into the rooms behind gates and doors
 **
******************************************************************************/
void EnvironmentFlora::SowSeed( const float x, const float y )
{
    static constexpr float TWO_PI = 6.28318530718F;

    const float    spacing = (float)std::max( (int)PlantSpacing, 1 );
    const uint32_t level   = ((const EnvironmentZones*)nullptr != m_zones) ? m_zones->ZoneOf( x, y ) : 0U;

    std::uniform_real_distribution<float> angle( 0.0F, TWO_PI );
    std::uniform_real_distribution<float> reach( 0.5F * spacing, 1.5F * spacing );

    for (int n = 0; n < SPOT_TRIES; n++)
    {
        const float a  = angle( m_generator );
        const float d  = reach( m_generator );
        const float sx = x + d * std::cos( a );
        const float sy = y + d * std::sin( a );

        if (((const EnvironmentZones*)nullptr != m_zones) && (m_zones->ZoneOf( sx, sy ) != level))
        {
            continue;
        }

        if (PlaceForPlant( sx, sy ))
        {
            return;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Eaten fruit goes, rotten fruit goes and may grow into a plant
 **
******************************************************************************/
void EnvironmentFlora::UpdateFruit( const float stepTime )
{
    std::uniform_real_distribution<float> chance( 0.0F, 1.0F );

    for (size_t n = m_fruit.size(); n > 0U; n--)
    {
        Fruit& fruit = *m_fruit[n - 1U].fruit;

        if (fruit.IsEaten())
        {
            m_statistics.fruitEaten++;
            RemoveFruit( n - 1U );
            continue;
        }

        fruit.Tick( stepTime );
        fruit.Crawl( std::max( (float)FruitSpeed, 0.0F ), m_generator );

        if (fruit.IsRotten())
        {
            const sf::Vector2f place = fruit.GetPosition();

            m_statistics.fruitRotten++;
            RemoveFruit( n - 1U ); // its body would block the new plant

            if (chance( m_generator ) < std::clamp( (float)SeedChance, 0.0F, 1.0F ))
            {
                SowSeed( place.x, place.y );
            }
            continue;
        }

        const sf::Vector2f& position = fruit.GetPosition();
        fruit.SetFoodFactor( ((const EnvironmentZones*)nullptr != m_zones) ? m_zones->FoodFactor( position.x, position.y ) : 1.0F );
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentFlora::Update( const float stepTime )
{
    if ((bool)Enabled == false)
    {
        return;
    }

    UpdateFruit( stepTime );
    UpdatePlants( stepTime );
    GuardPlants();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentFlora::Statistics EnvironmentFlora::GetStatistics()
{
    Statistics statistics = m_statistics;

    statistics.plants = 0U;
    for (unsigned int n = 0U; n < Count(); n++)
    {
        statistics.plants += smart_ptr_isValid( GetPlant( n ) ) ? 1U : 0U;
    }
    statistics.fruit = (uint32_t)m_fruit.size();

    return statistics;
}

/*****************************************************************************/
/**
  * @brief Recreates plants stored in the configuration
 **
******************************************************************************/
smart_ptr<codeframe::Object> EnvironmentFlora::Create(
                                                       const std::string& className,
                                                       const std::string& objName,
                                                       const std::vector<codeframe::VariantValue>& params
                                                      )
{
    if (className == "Plant")
    {
        codeframe::Point2D<int> position;

        for (auto it = params.begin(); it != params.end(); ++it)
        {
            if ((it->GetType() == codeframe::TYPE_VECTOR) && it->IsName( "Pos" ))
            {
                position.FromStringCallback( it->ValueString );
            }
        }

        smart_ptr<Plant> obj = smart_ptr<Plant>( new Plant( objName, position ) );

        (void)InsertObject( obj );
        signalElementAdd.Emit( obj );

        return obj;
    }

    return smart_ptr<codeframe::Object>();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnvironmentFlora::NearestFruit( const float x, const float y, const float radius, sf::Vector2f& position ) const
{
    float best  = radius * radius;
    bool  found = false;

    for (const FruitSlot& slot : m_fruit)
    {
        if (slot.fruit->IsEaten())
        {
            continue;
        }

        const sf::Vector2f& at = slot.fruit->GetPosition();
        const float         dx = at.x - x;
        const float         dy = at.y - y;
        const float         d  = dx * dx + dy * dy;

        if (d < best)
        {
            best     = d;
            position = at;
            found    = true;
        }
    }
    return found;
}
