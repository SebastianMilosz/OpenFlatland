#include "entity_factory.hpp"

#include <typeinfo.hpp>
#include <utilities/LoggerUtilities.h>
#include <reference_manager.hpp>

#include <algorithm>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <set>
#include <cmath>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityFactory::EntityFactory( const std::string& name, ObjectNode* parent ) :
    ObjectContainer( name, parent ),
    InitialEnergy  ( this, "InitialEnergy"  , 1000.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Starting energy of a creature") ),
    Reproduction   ( this, "Reproduction"   , true   , cPropertyInfo().Kind( KIND_LOGIC  ).Description("Creatures with enough energy split into two") ),
    ReproduceEnergy( this, "ReproduceEnergy", 1500.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Energy at which a creature splits, each half gets half") ),
    MutationRate   ( this, "MutationRate"   , 0.1F   , cPropertyInfo().Kind( KIND_REAL   ).Description("Strength of mutations in a child, 0 = exact copy") ),
    MinPopulation  ( this, "MinPopulation"  , 10     , cPropertyInfo().Kind( KIND_NUMBER ).Description("Below this, children of the fittest creature so far are added") ),
    MaxPopulation  ( this, "MaxPopulation"  , 100    , cPropertyInfo().Kind( KIND_NUMBER ).Description("No reproduction above this population") ),
    BrainSize      ( this, "BrainSize"      , Point2D<unsigned int>( 32U, 32U ), cPropertyInfo().Kind( KIND_2DPOINT, KIND_NUMBER ).Description("Neuron grid of every brain. Learned networks keep the bottom right corner when it grows") ),
    m_generator( std::random_device()() ),
    m_fittest( nullptr )
{
    //ctor
}

/*****************************************************************************/
/**
  * @brief Gives starting energy to new creatures, removes creatures without energy.
  *        Called once per step, after the world was synchronized
 **
******************************************************************************/
void EntityFactory::UpdateLife()
{
    // Iterate backward, Dispose erases from the container
    for ( int n = (int)Count() - 1; n >= 0; n-- )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) == false )
        {
            continue;
        }

        EntityEnergy& energy = entity->Energy();

        entity->GetEngine().GetNetwork().EnsureSize( BrainSize.GetConstValue() );

        if ( energy.IsInitialized() == false )
        {
            energy.Initialize( (float)InitialEnergy );

            // Creatures without senses and muscles get the default ones
            if ( entity->GetEngine().HasWiring() == false )
            {
                entity->GetEngine().CreateDefaultWiring();
            }
            else
            {
                // Wired before these senses existed
                entity->GetEngine().EnsureVectorInput( "../../../Energy.EnergyVector" );
                entity->GetEngine().EnsureVectorInput( "../../../Scent.ScentVector" );
                entity->GetEngine().EnsureVectorInput( "../../../Motion.MotionVector" );
                entity->GetEngine().EnsureVectorInput( "../../../Motion.MotionSense" );
            }
        }
        else if ( energy.IsDepleted() == true )
        {
            LOGGER( LOG_INFO << "Creature " << entity->Identity().ObjectName() << " died: age " << (int)energy.GetAgeSteps()
                             << " steps, meals " << (int)energy.GetMeals() << ", energy gained " << (int)energy.GetEnergyGained() );

            // Position is read before the physics body is removed
            if ( (const b2Body*)nullptr != entity->GetDescriptor().Body )
            {
                const Point2D<int> position = PositionOf( *entity );
                RememberIfFittest( entity, position );
                signalEntityDied.Emit( position );
            }

            (void)Dispose( entity );
        }
    }

    Reproduce();
    GuardPopulation();
}

/*****************************************************************************/
/**
  * @brief Food found over the whole life, age decides between equals
 **
******************************************************************************/
float EntityFactory::Fitness( Entity& entity )
{
    return entity.Energy().GetEnergyGained() + 0.001F * (float)entity.Energy().GetAgeSteps();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Point2D<int> EntityFactory::PositionOf( Entity& entity )
{
    const b2Body* body = entity.GetDescriptor().Body;

    if ( (const b2Body*)nullptr == body )
    {
        return Point2D<int>( (int)entity.X, (int)entity.Y );
    }

    const b2Vec2 position = PhysicsBody::sDescriptor::Meters2Pixels( body->GetPosition() );
    return Point2D<int>( (int)position.x, (int)position.y );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
unsigned int EntityFactory::ValidCount()
{
    unsigned int cnt = 0U;

    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        if ( smart_ptr_isValid( Get( n ) ) )
        {
            cnt++;
        }
    }
    return cnt;
}

/*****************************************************************************/
/**
  * @brief Keeps the fittest creature (also after death) for the extinction guard
 **
******************************************************************************/
void EntityFactory::RememberIfFittest( smart_ptr<Entity> entity, const Point2D<int>& position )
{
    const float fitness = Fitness( *entity );

    if ( fitness > m_fittestFitness )
    {
        m_fittest         = entity;
        m_fittestFitness  = fitness;
        m_fittestPosition = position;
    }
}

/*****************************************************************************/
/**
  * @brief Creatures with enough energy split, the child gets half of it
 **
******************************************************************************/
void EntityFactory::Reproduce()
{
    if ( (bool)Reproduction == false )
    {
        return;
    }

    // Parents are collected first, children are added to the container
    std::vector< smart_ptr<Entity> > parents;

    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) && entity->Energy().IsInitialized() &&
             ((float)entity->Energy().Energy >= (float)ReproduceEnergy) )
        {
            parents.push_back( entity );
        }
    }

    for ( smart_ptr<Entity>& parent : parents )
    {
        if ( (int)ValidCount() >= (int)MaxPopulation )
        {
            break;
        }

        const float half = (float)parent->Energy().Energy * 0.5F;
        parent->Energy().Energy = half;

        (void)CreateChild( *parent, PositionOf( *parent ), half );
    }
}

/*****************************************************************************/
/**
  * @brief Below the minimum population a child of the fittest creature so far is added
 **
******************************************************************************/
void EntityFactory::GuardPopulation()
{
    if ( (int)ValidCount() >= (int)MinPopulation )
    {
        return;
    }

    // Fittest living creature, it may beat the remembered one
    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) && entity->Energy().IsInitialized() )
        {
            RememberIfFittest( entity, PositionOf( *entity ) );
        }
    }

    if ( smart_ptr_isValid( m_fittest ) == false )
    {
        return;
    }

    // A living parent gives birth where it is, a dead one where it died. One per step
    const bool        alive    = ( (const b2Body*)nullptr != m_fittest->GetDescriptor().Body );
    const Point2D<int> position = alive ? PositionOf( *m_fittest ) : m_fittestPosition;

    (void)CreateChild( *m_fittest, position, (float)InitialEnergy );
}

/*****************************************************************************/
/**
  * @brief Child with the parent's wiring, mutated brain and genome
 **
******************************************************************************/
smart_ptr<Entity> EntityFactory::CreateChild( Entity& parent, const Point2D<int>& position, const float energy )
{
    // Small offset, the physics pushes parent and child apart
    std::uniform_int_distribution<int> offset( -2, 2 );
    smart_ptr<Entity> child = Create( position.X() + offset( m_generator ), position.Y() + offset( m_generator ), 0 );

    const float rate = std::max( (float)MutationRate, 0.0F );

    child->GetEngine().CopyWiringFrom( parent.GetEngine() );
    child->GetEngine().GetNetwork().CopyBrainFrom( parent.GetEngine().GetNetwork(),
                                                   WEIGHT_NOISE * rate / 0.1F, (rate > 0.0F) ? CLEAR_CHANCE : 0.0F );
    MutateGenome( *child, parent );

    child->Generation       = (int)parent.Generation + 1;
    child->Energy().Energy  = energy; // kept by Initialize, it only fills empty creatures

    LOGGER( LOG_INFO << "Creature " << child->Identity().ObjectName() << " born from " << parent.Identity().ObjectName()
                     << ", generation " << (int)child->Generation << ", energy " << (int)energy );

    return child;
}

/*****************************************************************************/
/**
  * @brief Multiplicative mutation keeps the sign and scale, a small additive part
  *        lets values leave zero
 **
******************************************************************************/
float EntityFactory::Mutate( const float value, const float minValue, const float maxValue )
{
    const float rate = std::max( (float)MutationRate, 0.0F );

    if ( rate <= 0.0F )
    {
        return std::clamp( value, minValue, maxValue );
    }

    std::normal_distribution<float> noise( 0.0F, 1.0F );

    const float mutated = value * std::exp( rate * noise( m_generator ) ) + 0.01F * rate * (maxValue - minValue) * noise( m_generator );
    return std::clamp( mutated, minValue, maxValue );
}

/*****************************************************************************/
/**
  * @brief Heritable parameters: learning, senses and body. The energy cost of
  *        moving is not heritable, evolution would just make moving free
 **
******************************************************************************/
void EntityFactory::MutateGenome( Entity& child, Entity& parent )
{
    SpikingNeuralNetwork& childNet  = child.GetEngine().GetNetwork();
    SpikingNeuralNetwork& parentNet = parent.GetEngine().GetNetwork();

    childNet.StdpRate       = Mutate( (float)parentNet.StdpRate      , 0.001F, 0.2F  );
    childNet.RewardRate     = Mutate( (float)parentNet.RewardRate    , 0.0F  , 2.0F  );
    childNet.TargetRate     = Mutate( (float)parentNet.TargetRate    , 0.005F, 0.2F  );
    childNet.InhibitoryGain = Mutate( (float)parentNet.InhibitoryGain, 0.5F  , 10.0F );
    childNet.Leak           = Mutate( (float)parentNet.Leak          , 0.005F, 0.5F  );

    child.Scent().Range          = Mutate( (float)parent.Scent().Range         , 30.0F, 400.0F );
    child.Scent().SensorDistance = Mutate( (float)parent.Scent().SensorDistance, 5.0F , 60.0F  );
    child.Scent().SensorAngle    = Mutate( (float)parent.Scent().SensorAngle   , 5.0F , 90.0F  );
    child.Scent().RewardGain     = Mutate( (float)parent.Scent().RewardGain    , 0.0F , 100.0F );

    child.Motion().MaxForward    = Mutate( (float)parent.Motion().MaxForward   , 0.5F , 5.0F   );
    child.Motion().MaxRotation   = Mutate( (float)parent.Motion().MaxRotation  , 30.0F, 360.0F );
    child.Motion().MotorRateFull = Mutate( (float)parent.Motion().MotorRateFull, 0.03F, 0.5F   );
    child.Motion().MoveCost      = (float)parent.Motion().MoveCost;

    // Environment settings of the creature are copied as they are
    child.Energy().FullEnergy = (float)parent.Energy().FullEnergy;
    child.Energy().Metabolism = (float)parent.Energy().Metabolism;

    // Ray count must stay, the inherited brain addresses vision inputs by position. Field of view mutates
    child.Vision().RaysCnt  = (unsigned int)parent.Vision().RaysCnt;
    child.Vision().RaysSize = (unsigned int)parent.Vision().RaysSize;

    std::normal_distribution<float> angleNoise( 0.0F, 50.0F * std::max( (float)MutationRate, 0.0F ) );

    int startAngle = (int)parent.Vision().RaysStartingAngle + (int)std::lround( angleNoise( m_generator ) );
    int endAngle   = (int)parent.Vision().RaysEndingAngle   + (int)std::lround( angleNoise( m_generator ) );

    startAngle = std::clamp( startAngle, -180, 170 );
    endAngle   = std::clamp( endAngle, startAngle + 10, std::min( startAngle + 360, 180 ) );

    child.Vision().RaysStartingAngle = startAngle;
    child.Vision().RaysEndingAngle   = endAngle;
}

/*****************************************************************************/
/**
  * @brief Compares addresses only, the shell may already be gone
 **
******************************************************************************/
smart_ptr<Entity> EntityFactory::Find( const EntityShell* shell )
{
    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) && (static_cast<const EntityShell*>( smart_ptr_getRaw( entity ) ) == shell) )
        {
            return entity;
        }
    }

    return smart_ptr<Entity>( nullptr );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EntityFactory::Dispose( smart_ptr<codeframe::ObjectNode> obj )
{
    smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( obj );

    if ( smart_ptr_isValid( entity ) )
    {
        signalEntityDel.Emit( entity );
    }

    return ObjectContainer::Dispose( obj );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityFactory::CalculateNeuralNetworks()
{
    // Container is read on one thread, the networks are independent and run in parallel
    std::vector<Entity*> entities;
    entities.reserve( Count() );

    for ( unsigned int n = 0; n < Count(); n++ )
    {
        smart_ptr<ObjectNode> serializableObj = Get( n );

        Entity* entityObj = static_cast<Entity*>( smart_ptr_getRaw( serializableObj ) );

        if ( (Entity*)nullptr != entityObj )
        {
            entities.push_back( entityObj );
        }
    }

    // Senses into the slots, one batched step of all brains, muscles from the slots
    const bool parallel = m_parallel || ((int)entities.size() >= PHASES_PARALLEL_CREATURES);

    #pragma omp parallel for schedule(dynamic, 1) if(parallel)
    for ( int n = 0; n < (int)entities.size(); n++ )
    {
        entities[n]->PrepareNeuralNetworks();
    }

    NeuralPopulation::Instance().Step( m_parallel );

    #pragma omp parallel for schedule(dynamic, 1) if(parallel)
    for ( int n = 0; n < (int)entities.size(); n++ )
    {
        entities[n]->FinishNeuralNetworks();
    }
}

/*****************************************************************************/
/**
  * @brief Creatures that never ran keep their brain in the configuration
 **
******************************************************************************/
void EntityFactory::SaveBrains()
{
    const std::filesystem::path directory( NeuralPopulation::Instance().GetBrainDirectory() );
    std::error_code             error;

    std::filesystem::create_directories( directory, error );

    std::set<std::string> written;
    unsigned int          inConfiguration = 0U;

    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) == false )
        {
            continue;
        }

        std::string fileName;
        if ( entity->GetEngine().GetNetwork().SaveBrainFile( fileName ) )
        {
            written.insert( fileName );
        }
        else
        {
            inConfiguration++;
        }
    }

    // Only own checkpoint files are removed, nothing else in the folder is touched
    unsigned int removed = 0U;

    for ( const auto& item : std::filesystem::directory_iterator( directory, error ) )
    {
        const std::string name = item.path().filename().string();

        if ( item.is_regular_file() && (name.rfind( "brain_", 0U ) == 0U) && (item.path().extension() == ".snnb") &&
             (written.count( name ) == 0U) && std::filesystem::remove( item.path(), error ) )
        {
            removed++;
        }
    }

    LOGGER( LOG_INFO << "Brains saved: " << (int)written.size() << " files in " << directory.string()
                     << ", " << (int)inConfiguration << " in the configuration, " << (int)removed << " old files removed" );
}

/*****************************************************************************/
/**
  * @brief File name from the creature name, generation and time
 **
******************************************************************************/
std::string EntityFactory::ExportBrain( Entity& entity, const std::string& directory )
{
    std::error_code error;
    std::filesystem::create_directories( directory, error );

    const std::time_t now = std::time( nullptr );
    char              stamp[32];
    std::strftime( stamp, sizeof( stamp ), "%Y%m%d_%H%M%S", std::localtime( &now ) );

    std::string name = entity.Identity().ObjectName();
    for ( char& c : name )
    {
        c = std::isalnum( static_cast<unsigned char>( c ) ) ? c : '_';
    }

    const std::string path = directory + "/" + name + "_gen" + std::to_string( (int)entity.Generation ) + "_" + stamp + ".snnb";

    // Everything needed to use the brain elsewhere: where it comes from, and the body it
    // learned with (ports are in the file). Inputs were normalized by the sandbox layers
    const NeuralPopulation::Provenance provenance =
    {
        { "kind"                   , "export" },
        { "producer"               , "OpenFlatland" },
        { "exported"               , stamp },
        { "creature"               , entity.Identity().ObjectName() },
        { "generation"             , std::to_string( (int)entity.Generation ) },
        { "fitness"                , std::to_string( Fitness( entity ) ) },
        { "age_steps"              , std::to_string( (unsigned long long)entity.Energy().GetAgeSteps() ) },
        { "meals"                  , std::to_string( (unsigned long long)entity.Energy().GetMeals() ) },
        { "energy_gained"          , std::to_string( entity.Energy().GetEnergyGained() ) },
        { "step_time_s"            , "0.016667" },
        { "body.max_forward"       , std::to_string( (float)entity.Motion().MaxForward ) },
        { "body.max_rotation"      , std::to_string( (float)entity.Motion().MaxRotation ) },
        { "body.motor_rate_full"   , std::to_string( (float)entity.Motion().MotorRateFull ) },
        { "vision.rays"            , std::to_string( (unsigned int)entity.Vision().RaysCnt ) },
        { "vision.ray_length"      , std::to_string( (unsigned int)entity.Vision().RaysSize ) },
        { "vision.angle_start"     , std::to_string( (int)entity.Vision().RaysStartingAngle ) },
        { "vision.angle_end"       , std::to_string( (int)entity.Vision().RaysEndingAngle ) },
        { "scent.range"            , std::to_string( (float)entity.Scent().Range ) },
        { "scent.sensor_distance"  , std::to_string( (float)entity.Scent().SensorDistance ) },
        { "scent.sensor_angle"     , std::to_string( (float)entity.Scent().SensorAngle ) },
        { "input_encoding"         , "fixed, clamped to 0..1: vision per ray (distance / ray_length, food = (G - max(R,B)) / 255 of the hit RGB), "
                                                           "energy fill 0..1, scent 0..1, motor copy 0..1, movement (v + 1) / 2 of -1..1; outputs are rates 0..1" }
    };

    if ( entity.GetEngine().GetNetwork().ExportBrain( path, provenance ) == false )
    {
        LOGGER( LOG_WARNING << "Brain of " << entity.Identity().ObjectName() << " not exported (never ran?)" );
        return std::string();
    }

    LOGGER( LOG_INFO << "Brain of " << entity.Identity().ObjectName() << " exported to " << path );
    return path;
}

/*****************************************************************************/
/**
  * @brief Fittest living creature, or the remembered one when it was fitter
 **
******************************************************************************/
std::string EntityFactory::ExportBest( const std::string& directory )
{
    smart_ptr<Entity> best        = m_fittest;
    float             bestFitness = smart_ptr_isValid( m_fittest ) ? m_fittestFitness : -1.0F;

    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) && entity->Energy().IsInitialized() && (Fitness( *entity ) > bestFitness) )
        {
            best        = entity;
            bestFitness = Fitness( *entity );
        }
    }

    if ( smart_ptr_isValid( best ) == false )
    {
        LOGGER( LOG_WARNING << "No creature to export" );
        return std::string();
    }
    return ExportBrain( *best, directory );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<Entity> EntityFactory::Create( int x, int y, int z )
{
    smart_ptr<Entity> entity;

    {
        // As when loading: links between the creature parts are resolved once,
        // after the creature is complete and in the tree
        codeframe::ReferenceManager::Inhibit inhibit( *this );

        entity = smart_ptr<Entity>( new Entity( "Unknown", x, y ) );
        InsertObject( entity );
    }

    signalEntityAdd.Emit( entity );

    return entity;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<codeframe::Object> EntityFactory::Create(
                                                        const std::string& className,
                                                        const std::string& objName,
                                                        const std::vector<codeframe::VariantValue>& params )
{
    if ( className == "Entity" )
    {
        int x( 0 );
        int y( 0 );

        for ( auto it = params.begin(); it != params.end(); ++it )
        {
            if ( it->GetType() == codeframe::TYPE_INT )
            {
                     if ( it->IsName( "X" ) )
                {
                    x = it->IntegerValue();
                }
                else if ( it->IsName( "Y" ) )
                {
                    y = it->IntegerValue();
                }
            }
        }

        smart_ptr<Entity> obj = smart_ptr<Entity>( new Entity( objName, x, y ) );

        (void)InsertObject( obj );

        signalEntityAdd.Emit( obj );

        return obj;
    }

    return smart_ptr<codeframe::Object>();
}
