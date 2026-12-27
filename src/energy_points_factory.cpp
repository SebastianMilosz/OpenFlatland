#include "energy_points_factory.hpp"
#include "environment_zones.hpp"

#include <utilities/LoggerUtilities.h>

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnergyPointsFactory::EnergyPointsFactory( const std::string& name, ObjectNode* parent ) :
    ObjectContainer( name, parent ),
    RandomSpawn  ( this, "RandomSpawn"  , false                , cPropertyInfo().Kind( KIND_LOGIC   ).Description("Spawn energy points at random positions") ),
    SeedOnDeath  ( this, "SeedOnDeath"  , true                 , cPropertyInfo().Kind( KIND_LOGIC   ).Description("A starved creature leaves an energy source") ),
    SeedPermanent( this, "SeedPermanent", false                , cPropertyInfo().Kind( KIND_LOGIC   ).Description("Seeded source regrows after eaten, otherwise eaten once") ),
    MaxCount     ( this, "MaxCount"     , 20                   , cPropertyInfo().Kind( KIND_NUMBER  ).Description("Maximum number of energy points") ),
    SpawnChance  ( this, "SpawnChance"  , 0.01F                , cPropertyInfo().Kind( KIND_REAL    ).Description("Chance to spawn a point per step") ),
    AreaStart    ( this, "AreaStart"    , Point2D<int>(0, 0)   , cPropertyInfo().Kind( KIND_2DPOINT ).Description("Spawn area top left") ),
    AreaEnd      ( this, "AreaEnd"      , Point2D<int>(800, 600), cPropertyInfo().Kind( KIND_2DPOINT ).Description("Spawn area bottom right") ),
    InitialEnergy( this, "InitialEnergy", 10.0F                , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy of a new point") ),
    MaxEnergy    ( this, "MaxEnergy"    , 500.0F               , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy of a fully grown point") ),
    GrowRate     ( this, "GrowRate"     , 0.5F                 , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy added per step") ),
    SeasonPeriod ( this, "SeasonPeriod" , 600.0F               , cPropertyInfo().Kind( KIND_REAL    ).Description("Seconds of one year: summer, winter and back") ),
    SeasonDepth  ( this, "SeasonDepth"  , 0.0F                 , cPropertyInfo().Kind( KIND_REAL    ).Description("Growth lost in the middle of winter, 0 = no seasons, 1 = seasonal sources stop growing") ),
    SeasonLevel  ( this, "SeasonLevel"  , 0                    , cPropertyInfo().Kind( KIND_NUMBER  ).Description("Sources up to this zone level have seasons, deeper ones grow all year (explorers find food in winter)") ),
    m_generator( std::chrono::system_clock::now().time_since_epoch().count() )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<EnergyPoint> EnergyPointsFactory::CreatePoint( const codeframe::Point2D<int>& position, const bool permanent )
{
    smart_ptr<EnergyPoint> obj = smart_ptr<EnergyPoint>( new EnergyPoint( "point", position ) );

    obj->Energy    = (float)InitialEnergy;
    obj->MaxEnergy = (float)MaxEnergy;
    obj->GrowRate  = (float)GrowRate;
    obj->Permanent = permanent;

    (void)InsertObject( obj );
    signalElementAdd.Emit( obj );
    return obj;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnergyPointsFactory::Dispose( smart_ptr<codeframe::ObjectNode> obj )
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
  * @brief
 **
******************************************************************************/
void EnergyPointsFactory::SeedFromDeath( codeframe::Point2D<int> position )
{
    if ((bool)SeedOnDeath == true)
    {
        (void)CreatePoint( position, (bool)SeedPermanent );
        LOGGER( LOG_INFO << "Energy source seeded at " << position.X() << ";" << position.Y() );
    }
}

/*****************************************************************************/
/**
  * @brief Called once per step, after the world was synchronized
 **
******************************************************************************/
void EnergyPointsFactory::Update()
{
    m_seasonSteps++;

    const bool winter = (GetSeasonFactor() < 0.5F);

    if (winter != m_winter)
    {
        m_winter = winter;
        LOGGER( LOG_INFO << (winter ? "Season: winter, sources up to zone level " : "Season: summer, sources up to zone level ")
                         << (int)SeasonLevel << (winter ? " grow slowly" : " grow again") );
    }

    RemoveEaten();
    Spawn();
    UpdateFoodFactors();
}

/*****************************************************************************/
/**
  * @brief Meal value of every source from its zone, follows moved sources
 **
******************************************************************************/
void EnergyPointsFactory::UpdateFoodFactors()
{
    const float season = GetSeasonFactor();

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<EnergyPoint> point = smart_dynamic_pointer_cast<EnergyPoint>( Get( n ) );

        if (smart_ptr_isValid( point ))
        {
            const Point2D<int>& position = point->Position.GetConstValue();
            point->SetFoodFactor( ((const EnvironmentZones*)nullptr != m_zones) ? m_zones->FoodFactor( (float)position.X(), (float)position.Y() ) : 1.0F );

            const uint32_t level = ((const EnvironmentZones*)nullptr != m_zones) ? m_zones->ZoneOf( (float)position.X(), (float)position.Y() ) : 0U;
            point->SetGrowFactor( ((int)level <= (int)SeasonLevel) ? season : 1.0F );
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
unsigned int EnergyPointsFactory::ValidCount()
{
    unsigned int cnt = 0U;

    for (unsigned int n = 0U; n < Count(); n++)
    {
        if (smart_ptr_isValid( Get( n ) ))
        {
            cnt++;
        }
    }
    return cnt;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnergyPointsFactory::RemoveEaten()
{
    // Iterate backward, Dispose erases from the container
    for (int n = (int)Count() - 1; n >= 0; n--)
    {
        smart_ptr<EnergyPoint> point = smart_dynamic_pointer_cast<EnergyPoint>( Get( n ) );

        if (smart_ptr_isValid( point ) && point->IsEaten())
        {
            (void)Dispose( point );
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnergyPointsFactory::Spawn()
{
    if (((bool)RandomSpawn == false) || ((int)ValidCount() >= (int)MaxCount))
    {
        return;
    }

    std::uniform_real_distribution<float> chance(0.0F, 1.0F);

    if (chance(m_generator) >= (float)SpawnChance)
    {
        return;
    }

    // Zones on: anywhere inside the zone shapes, larger zones get more sources
    Point2D<int> inZone;

    if (((const EnvironmentZones*)nullptr != m_zones) && (m_zones->Enabled.GetConstValue() == true) &&
        m_zones->RandomPointInside( m_generator, inZone ))
    {
        (void)CreatePoint( inZone, false );
        return;
    }

    const Point2D<int>& areaStart = AreaStart.GetConstValue();
    const Point2D<int>& areaEnd   = AreaEnd.GetConstValue();

    std::uniform_int_distribution<int> posX(std::min(areaStart.X(), areaEnd.X()), std::max(areaStart.X(), areaEnd.X()));
    std::uniform_int_distribution<int> posY(std::min(areaStart.Y(), areaEnd.Y()), std::max(areaStart.Y(), areaEnd.Y()));

    (void)CreatePoint( Point2D<int>(posX(m_generator), posY(m_generator)), false );
}

/*****************************************************************************/
/**
  * @brief Recreates points stored in the configuration file
 **
******************************************************************************/
smart_ptr<codeframe::Object> EnergyPointsFactory::Create(
                                                        const std::string& className,
                                                        const std::string& objName,
                                                        const std::vector<codeframe::VariantValue>& params
                                                       )
{
    if ( className == "EnergyPoint" )
    {
        codeframe::Point2D<int> position;

        for ( auto it = params.begin(); it != params.end(); ++it )
        {
            if ( it->GetType() == codeframe::TYPE_VECTOR && it->IsName( "Pos" ) )
            {
                position.FromStringCallback( it->ValueString );
            }
        }

        smart_ptr<EnergyPoint> obj = smart_ptr<EnergyPoint>( new EnergyPoint( objName, position ) );
        (void)InsertObject( obj );
        signalElementAdd.Emit( obj );
        return obj;
    }

    return smart_ptr<codeframe::Object>();
}

/*****************************************************************************/
/**
  * @brief Cosine year starting in summer: 1 in summer, 1 - SeasonDepth in the
  *        middle of winter
 **
******************************************************************************/
float EnergyPointsFactory::GetSeasonFactor() const
{
    static constexpr float TWO_PI         = 6.28318530718F;
    static constexpr float STEPS_PER_SEC  = 60.0F;

    const float depth = std::clamp( SeasonDepth.GetConstValue(), 0.0F, 1.0F );

    if (depth <= 0.0F)
    {
        return 1.0F;
    }

    const float period = std::max( SeasonPeriod.GetConstValue(), 1.0F ) * STEPS_PER_SEC;
    const float year   = std::fmod( (float)m_seasonSteps, period ) / period;

    return 1.0F - depth * 0.5F * (1.0F - std::cos( TWO_PI * year ));
}
