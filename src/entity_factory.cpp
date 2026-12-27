#include "entity_factory.hpp"
#include "environment_zones.hpp"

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
    ReproduceEnergy( this, "ReproduceEnergy", 1200.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Energy at which a creature splits, each half gets half") ),
    MutationRate   ( this, "MutationRate"   , 0.1F   , cPropertyInfo().Kind( KIND_REAL   ).Description("Strength of mutations in a child, 0 = exact copy") ),
    MinPopulation  ( this, "MinPopulation"  , 10     , cPropertyInfo().Kind( KIND_NUMBER ).Description("Below this, children of the best creatures so far are added in the safe zone (level 0)") ),
    MaxPopulation  ( this, "MaxPopulation"  , 100    , cPropertyInfo().Kind( KIND_NUMBER ).Description("No reproduction above this population") ),
    BrainSize      ( this, "BrainSize"      , Point2D<unsigned int>( 32U, 32U ), cPropertyInfo().Kind( KIND_2DPOINT, KIND_NUMBER ).Description("Neuron grid of creatures made from scratch (Add Node), children inherit the size of their parent") ),
    BrainSizeChance( this, "BrainSizeChance", 0.05F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Chance that the brain of a child is one size larger or smaller (8 neurons per side, 16..48)") ),
    BrainCost      ( this, "BrainCost"      , 0.01F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Energy a brain uses per step for every 1000 neurons, a large brain must pay for itself") ),
    PainScale      ( this, "PainScale"      , 3.0F   , cPropertyInfo().Kind( KIND_REAL   ).Description("Pain multiplier of all creatures, on top of their pain gain gene") ),
    InnateRetain   ( this, "InnateRetain"   , 0.9F   , cPropertyInfo().Kind( KIND_REAL   ).Description("Share of the inherited (innate) bond a child keeps, below 1 an instinct nobody uses fades over generations") ),
    InnateTransfer ( this, "InnateTransfer" , 0.1F   , cPropertyInfo().Kind( KIND_REAL   ).Description("Share of what the parent learned that becomes innate in the child. With 1 - InnateRetain the innate bond is the average of what the ancestors learned") ),
    MaxForwardSpeed ( this, "MaxForwardSpeed" , 2.0F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Forward speed of every creature at full motor rate [m/s], not inherited") ),
    MaxRotationSpeed( this, "MaxRotationSpeed", 180.0F, cPropertyInfo().Kind( KIND_REAL   ).Description("Rotation speed of every creature at full motor rate [deg/s], not inherited") ),
    PredatorDrain   ( this, "PredatorDrain"   , 1.5F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Energy a predator drains per step from every other creature it touches (not from predators)") ),
    PredatorGain    ( this, "PredatorGain"    , 0.5F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Share of the drained energy the predator gets, the rest is lost") ),
    PredatorChance  ( this, "PredatorChance"  , 0.02F , cPropertyInfo().Kind( KIND_REAL   ).Description("Chance that a child is born a predator when its parent is not, or the other way round") ),
    PredatorPlantShare( this, "PredatorPlantShare", 0.25F, cPropertyInfo().Kind( KIND_REAL ).Description("Share of the energy of fruit and food points a predator gets, it lives from hunting. Critters are meat, full value") ),
    PredatorUpkeep  ( this, "PredatorUpkeep"  , 0.05F , cPropertyInfo().Kind( KIND_REAL   ).Description("Extra energy a predator uses every step: a hunter that catches nothing starves") ),
    GuardPredatorShare( this, "GuardPredatorShare", 0.15F, cPropertyInfo().Kind( KIND_REAL ).Description("The extinction guard adds predators only while they are less than this share, otherwise the best prey") ),
    EscapeTime      ( this, "EscapeTime"      , 1.0F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Seconds a bitten creature runs away from the predator (flight reflex)") ),
    EscapeSprint    ( this, "EscapeSprint"    , 1.3F  , cPropertyInfo().Kind( KIND_REAL   ).Description("Speed of the flight relative to the normal speed, faster than the hunter") ),
    m_generator( std::random_device()() )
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

        EntityEnergy&         energy  = entity->Energy();
        SpikingNeuralNetwork& network = entity->GetEngine().GetNetwork();

        // Made from scratch: the default size. Afterwards a brain keeps its size, children inherit it
        if ( network.GetSide() == 0U )
        {
            network.EnsureSize( BrainSize.GetConstValue() );
        }

        // Same body for all: the world speed limits, only written when they differ
        EntityMotion& motion = entity->Motion();

        if ( (float)motion.MaxForward != (float)MaxForwardSpeed )
        {
            motion.MaxForward = (float)MaxForwardSpeed;
        }
        if ( (float)motion.MaxRotation != (float)MaxRotationSpeed )
        {
            motion.MaxRotation = (float)MaxRotationSpeed;
        }

        // A predator digests plant food badly
        energy.SetPlantShare( ((bool)energy.Predator == true) ? std::clamp( (float)PredatorPlantShare, 0.0F, 1.0F ) : 1.0F );

        // Thinking costs energy, more neurons more energy
        if ( energy.IsInitialized() == true )
        {
            const Point2D<unsigned int>& grid    = network.CellPoolSize.GetConstValue();
            const float                  neurons = (float)(grid.X() * grid.Y());

            energy.Energy = std::max( (float)energy.Energy - std::max( (float)BrainCost, 0.0F ) * neurons / 1000.0F, 0.0F );

            // The hunter body costs extra
            if ( (bool)energy.Predator == true )
            {
                energy.Energy = std::max( (float)energy.Energy - std::max( (float)PredatorUpkeep, 0.0F ), 0.0F );
            }
        }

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
                entity->GetEngine().EnsureVectorInput( "../../../Vision.DangerVector" ); // appended, learned inputs keep their positions
                entity->GetEngine().EnsureVectorInput( "../../../Energy.PainVector" );   // appended after the danger sense
                entity->GetEngine().EnsureVectorInput( "../../../Vision.MechanismVector" ); // appended after the pain sense
            }
        }
        else if ( energy.IsDepleted() == true )
        {
            LOGGER( LOG_INFO << "Creature " << entity->Identity().ObjectName() << " died: age " << (int)energy.GetAgeSteps()
                             << " steps, meals " << (int)energy.GetMeals() << ", energy gained " << (int)energy.GetEnergyGained()
                             << ", hazard damage " << (int)energy.GetDamageTaken() );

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

    Hunt();
    Reproduce();
    GuardPopulation();
}

/*****************************************************************************/
/**
  * @brief Predators drain the other creatures they touch. The prey loses the
  *        energy like in a hazard (it feels pain), the predator gets a share.
  *        Predators do not drain each other
 **
******************************************************************************/
void EntityFactory::Hunt()
{
    const float drain = std::max( (float)PredatorDrain, 0.0F );
    const float gain  = std::clamp( (float)PredatorGain, 0.0F, 1.0F );

    if ( drain <= 0.0F )
    {
        return;
    }

    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> hunter = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( (smart_ptr_isValid( hunter ) == false) || ((bool)hunter->Energy().Predator == false) ||
             (hunter->Energy().IsInitialized() == false) || ((b2Body*)nullptr == hunter->GetDescriptor().Body) )
        {
            continue;
        }

        for ( b2ContactEdge* edge = hunter->GetDescriptor().Body->GetContactList(); edge != nullptr; edge = edge->next )
        {
            if ( edge->contact->IsTouching() == false )
            {
                continue;
            }

            EntityShell* prey = dynamic_cast<EntityShell*>( static_cast<PhysicsBody*>( edge->other->GetUserData() ) );

            if ( ((EntityShell*)nullptr == prey) || ((bool)prey->Energy().Predator == true) )
            {
                continue;
            }

            hunter->Energy().Absorb( gain * prey->Energy().Bite( drain ) );

            // Fight or flight: the bitten one runs away from the hunter, faster for a moment
            const b2Vec2 away = edge->other->GetPosition() - hunter->GetDescriptor().Body->GetPosition();
            prey->Motion().Startle( away, (int)std::lround( std::max( (float)EscapeTime, 0.0F ) * STEPS_PER_SECOND ),
                                    std::max( (float)EscapeSprint, 1.0F ) );
        }
    }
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
  * @brief Hall of fame: the best creatures so far (also after death) for the
  *        extinction guard and the brain export
 **
******************************************************************************/
void EntityFactory::RememberIfFittest( smart_ptr<Entity> entity, const Point2D<int>& position )
{
    const float        fitness = Fitness( *entity );
    std::vector<Fame>& hall    = m_hallOfFame[((bool)entity->Energy().Predator == true) ? HALL_PREDATOR : HALL_PREY];

    // A creature already in the hall is updated, it keeps gaining while alive
    auto known = std::find_if( hall.begin(), hall.end(),
                               [&entity]( const Fame& fame ) { return smart_ptr_getRaw( fame.entity ) == smart_ptr_getRaw( entity ); } );

    if ( known != hall.end() )
    {
        known->fitness  = std::max( known->fitness, fitness );
        known->position = position;
    }
    else if ( (hall.size() < HALL_OF_FAME) || (fitness > hall.back().fitness) )
    {
        if ( hall.size() >= HALL_OF_FAME )
        {
            hall.pop_back();
        }
        hall.push_back( { entity, fitness, position } );
    }
    else
    {
        return;
    }

    std::sort( hall.begin(), hall.end(), []( const Fame& a, const Fame& b ) { return a.fitness > b.fitness; } );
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
  * @brief Below the minimum population a child of one of the best creatures
  *        so far is added in the safe zone
 **
******************************************************************************/
void EntityFactory::GuardPopulation()
{
    if ( (int)ValidCount() >= (int)MinPopulation )
    {
        return;
    }

    // Living creatures may beat the remembered ones
    unsigned int living    = 0U;
    unsigned int predators = 0U;

    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) && entity->Energy().IsInitialized() )
        {
            living++;
            predators += ((bool)entity->Energy().Predator == true) ? 1U : 0U;
            RememberIfFittest( entity, PositionOf( *entity ) );
        }
    }

    // A predator only while their share stays below GuardPredatorShare, otherwise prey
    const float share        = std::clamp( (float)GuardPredatorShare, 0.0F, 1.0F );
    const bool  roomForHunter = ((float)(predators + 1U) <= share * (float)(living + 1U));
    size_t      kind          = roomForHunter ? HALL_PREDATOR : HALL_PREY;

    if ( m_hallOfFame[kind].empty() )
    {
        kind = (kind == HALL_PREDATOR) ? HALL_PREY : HALL_PREDATOR;
    }
    if ( m_hallOfFame[kind].empty() )
    {
        return;
    }

    std::vector<Fame>& hall = m_hallOfFame[kind];

    // Parent from the hall of fame, the better ones more often (rank weights 8, 7 .. 1)
    std::vector<float> weights;
    for ( size_t rank = 0U; rank < hall.size(); rank++ )
    {
        weights.push_back( (float)(hall.size() - rank) );
    }
    std::discrete_distribution<size_t> pick( weights.begin(), weights.end() );
    Fame& parent = hall[pick( m_generator )];

    // Born in the safe zone, otherwise where the parent is or died. One per step
    Point2D<int> position;
    const bool   safe = ((const EnvironmentZones*)nullptr != m_zones) && m_zones->RandomPointOfLevel( 0U, m_generator, position );

    if ( safe == false )
    {
        const bool alive = ( (const b2Body*)nullptr != parent.entity->GetDescriptor().Body );
        position = alive ? PositionOf( *parent.entity ) : parent.position;
    }

    smart_ptr<Entity> child = CreateChild( *parent.entity, position, (float)InitialEnergy );

    // No prey left to learn from: the child of a hunter is born as prey when hunters are enough
    if ( smart_ptr_isValid( child ) && ((bool)child->Energy().Predator == true) && (roomForHunter == false) )
    {
        child->Energy().Predator = false;
    }
}

/*****************************************************************************/
/**
  * @brief Child with the parent's wiring, mutated brain and genome
 **
******************************************************************************/
smart_ptr<Entity> EntityFactory::CreateChild( Entity& parent, const Point2D<int>& position, const float energy )
{
    // One body width away in a random direction, facing away: parent and child do not start
    // pressed together. Forward of a body at angle t is (-sin t, cos t)
    static constexpr float TWO_PI   = 6.28318530718F;
    static constexpr float RADTODEG = 57.2957795131F;

    std::uniform_real_distribution<float> direction( 0.0F, TWO_PI );
    const float away = direction( m_generator );

    smart_ptr<Entity> child = Create( position.X() + (int)std::lround( BIRTH_DISTANCE * std::cos( away ) ),
                                      position.Y() + (int)std::lround( BIRTH_DISTANCE * std::sin( away ) ), 0 );

    child->Rotation = away * RADTODEG + 90.0F;

    const float rate = std::max( (float)MutationRate, 0.0F );

    child->GetEngine().CopyWiringFrom( parent.GetEngine() );
    child->GetEngine().GetNetwork().CopyBrainFrom( parent.GetEngine().GetNetwork(),
                                                   WEIGHT_NOISE * rate / 0.1F, (rate > 0.0F) ? CLEAR_CHANCE : 0.0F,
                                                   std::clamp( (float)InnateRetain, 0.0F, 1.0F ), std::clamp( (float)InnateTransfer, 0.0F, 1.0F ) );
    MutateGenome( *child, parent );

    child->Generation       = (int)parent.Generation + 1;
    child->Energy().Energy  = energy; // kept by Initialize, it only fills empty creatures

    LOGGER( LOG_INFO << "Creature " << child->Identity().ObjectName() << " born from " << parent.Identity().ObjectName()
                     << ", generation " << (int)child->Generation << ", energy " << (int)energy );

    return child;
}

/*****************************************************************************/
/**
  * @brief Heritable values in mutation order. The ranges bound the mutation,
  *        the genome panel shows a creature within them
 **
******************************************************************************/
const std::vector<EntityFactory::Gene>& EntityFactory::Genes()
{
    using M = Gene::Mutation;

    static const std::vector<Gene> GENES =
    {
        // Brain: learning and neuron dynamics
        { "Brain size"      , "Brain" , "Neuron grid side, 16..48 in steps of 8. A larger brain costs more energy every step", (float)BRAIN_SIDE_MIN, (float)BRAIN_SIDE_MAX, false, M::STEP,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().GetSide(); },
          [](Entity& e, const float v)
          {
              const int side = std::clamp( (int)std::lround( v / (float)BRAIN_SIDE_STEP ) * BRAIN_SIDE_STEP, BRAIN_SIDE_MIN, BRAIN_SIDE_MAX );
              e.GetEngine().GetNetwork().EnsureSize( Point2D<unsigned int>( (unsigned int)side, (unsigned int)side ) );
          } },
        { "Stdp rate"       , "Brain" , "Weight change per causal spike pair", 0.001F, 0.2F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().StdpRate; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().StdpRate = v; } },
        { "Reward rate"     , "Brain" , "How strongly reward turns eligibility into weight", 0.0F, 2.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().RewardRate; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().RewardRate = v; } },
        { "Target rate"     , "Brain" , "Firing rate the homeostasis holds every neuron at", 0.005F, 0.2F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().TargetRate; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().TargetRate = v; } },
        { "Inhibitory gain" , "Brain" , "Strength of inhibitory synapses relative to excitatory", 0.5F, 10.0F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().InhibitoryGain; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().InhibitoryGain = v; } },
        { "Leak"            , "Brain" , "Membrane leak per step", 0.005F, 0.5F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().Leak; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().Leak = v; } },
        { "Threshold adapt" , "Brain" , "Threshold change per spike (homeostasis speed)", 0.005F, 0.5F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().ThresholdAdaptRate; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().ThresholdAdaptRate = v; } },
        { "Refractory steps", "Brain" , "Steps a neuron rests after a spike (rounded)", 1.0F, 10.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().RefractorySteps; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().RefractorySteps = v; } },
        { "Motor target"    , "Brain" , "Firing rate the motor neurons aim for (Motor rate full = full speed)", 0.005F, 0.5F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().OutputTargetRate; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().OutputTargetRate = v; } },
        { "Motor adapt"     , "Brain" , "Threshold change per spike of the motor neurons, how fast a silent motor wakes up", 0.005F, 1.0F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().OutputThresholdAdaptRate; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().OutputThresholdAdaptRate = v; } },
        { "Forgetting"      , "Brain" , "Seconds until a learned bond nobody rewards is half forgotten (innate bonds stay)", 30.0F, 3000.0F, true, M::SCALE,
          [](Entity& e) { return (float)e.GetEngine().GetNetwork().ForgetHalfLife; },
          [](Entity& e, const float v) { e.GetEngine().GetNetwork().ForgetHalfLife = v; } },

        // Senses: scent sensors and the vision field
        { "Scent range"     , "Senses", "Distance [px] at which the scent falls to 37%", 30.0F, 400.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Scent().Range; },
          [](Entity& e, const float v) { e.Scent().Range = v; } },
        { "Scent distance"  , "Senses", "Sensor distance from the body center [px]", 5.0F, 60.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Scent().SensorDistance; },
          [](Entity& e, const float v) { e.Scent().SensorDistance = v; } },
        { "Scent angle"     , "Senses", "Sensor angle from the heading [deg]", 5.0F, 90.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Scent().SensorAngle; },
          [](Entity& e, const float v) { e.Scent().SensorAngle = v; } },
        { "Scent reward"    , "Senses", "Reward for a rising scent, 0 = only eating is rewarded", 0.0F, 100.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Scent().RewardGain; },
          [](Entity& e, const float v) { e.Scent().RewardGain = v; } },
        { "Pain gain"       , "Senses", "Pain (negative reward) per energy a hazard drains in one step, 0 = hazards teach nothing", 0.0F, 1.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Energy().PainGain; },
          [](Entity& e, const float v) { e.Energy().PainGain = v; } },
        { "Vision start"    , "Senses", "Left edge of the field of view [deg]", -180.0F, 170.0F, false, M::ANGLE,
          [](Entity& e) { return (float)(int)e.Vision().RaysStartingAngle; },
          [](Entity& e, const float v) { e.Vision().RaysStartingAngle = (int)std::lround( v ); } },
        { "Vision end"      , "Senses", "Right edge of the field of view [deg]", -170.0F, 180.0F, false, M::ANGLE,
          [](Entity& e) { return (float)(int)e.Vision().RaysEndingAngle; },
          [](Entity& e, const float v) { e.Vision().RaysEndingAngle = (int)std::lround( v ); } },

        // Body: movement
        { "Max forward"     , "Body"  , "Forward speed at full motor rate [m/s], the same for all (MaxForwardSpeed)", 0.5F, 5.0F, false, M::NONE,
          [](Entity& e) { return (float)e.Motion().MaxForward; },
          [](Entity& e, const float v) { e.Motion().MaxForward = v; } },
        { "Max rotation"    , "Body"  , "Rotation speed at full motor rate [deg/s], the same for all (MaxRotationSpeed)", 30.0F, 360.0F, false, M::NONE,
          [](Entity& e) { return (float)e.Motion().MaxRotation; },
          [](Entity& e, const float v) { e.Motion().MaxRotation = v; } },
        { "Motor rate full" , "Body"  , "Motor neuron firing rate that means full speed", 0.03F, 0.5F, true, M::SCALE,
          [](Entity& e) { return (float)e.Motion().MotorRateFull; },
          [](Entity& e, const float v) { e.Motion().MotorRateFull = v; } },
        { "Withdrawal"      , "Body"  , "Built-in escape: while in pain the forward command is at least this, 0 = none", 0.0F, 1.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Motion().WithdrawalReflex; },
          [](Entity& e, const float v) { e.Motion().WithdrawalReflex = v; } },
        { "Scent taxis"     , "Body"  , "Built-in food seeking: a hungry creature turns to the stronger scent and moves on, 0 = none", 0.0F, 1.0F, false, M::SCALE,
          [](Entity& e) { return (float)e.Motion().ScentTaxis; },
          [](Entity& e, const float v) { e.Motion().ScentTaxis = v; } },
        { "Predator"        , "Body"  , "1 = hunter: drains energy from the other creatures it touches, red ring. Flips with PredatorChance", 0.0F, 1.0F, false, M::TOGGLE,
          [](Entity& e) { return ((bool)e.Energy().Predator == true) ? 1.0F : 0.0F; },
          [](Entity& e, const float v) { e.Energy().Predator = (v >= 0.5F); } }
    };

    return GENES;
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
    for ( const Gene& gene : Genes() )
    {
        if ( gene.mutation == Gene::Mutation::SCALE )
        {
            gene.set( child, Mutate( gene.get( parent ), gene.minValue, gene.maxValue ) );
        }
        else if ( gene.mutation == Gene::Mutation::STEP )
        {
            // Rarely one size larger or smaller, the learned network moves along
            std::uniform_real_distribution<float> chance( 0.0F, 1.0F );
            float value = gene.get( parent );

            if ( chance( m_generator ) < std::max( (float)BrainSizeChance, 0.0F ) )
            {
                value += ( chance( m_generator ) < 0.5F ) ? -(float)BRAIN_SIDE_STEP : (float)BRAIN_SIDE_STEP;
            }
            gene.set( child, std::clamp( value, gene.minValue, gene.maxValue ) );
        }
        else if ( gene.mutation == Gene::Mutation::TOGGLE )
        {
            // Mostly as the parent, rarely the other way
            std::uniform_real_distribution<float> chance( 0.0F, 1.0F );
            const bool on   = ( gene.get( parent ) >= 0.5F );
            const bool flip = ( chance( m_generator ) < std::clamp( (float)PredatorChance, 0.0F, 1.0F ) );

            gene.set( child, (on != flip) ? 1.0F : 0.0F );
        }
    }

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
  * @brief Muscles from the brain step started last time, senses into the
  *        slots, then the next brain step in the background: the CPU work
  *        until the next call (physics, senses, life) overlaps it. Muscles
  *        act one step (1/60 s) after the senses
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

    const bool parallel = m_parallel || ((int)entities.size() >= PHASES_PARALLEL_CREATURES);
    const float painScale = std::max( (float)PainScale, 0.0F );

    // The first brain access waits for the background step of the last call
    #pragma omp parallel for schedule(dynamic, 1) if(parallel)
    for ( int n = 0; n < (int)entities.size(); n++ )
    {
        entities[n]->FinishNeuralNetworks();
    }

    #pragma omp parallel for schedule(dynamic, 1) if(parallel)
    for ( int n = 0; n < (int)entities.size(); n++ )
    {
        entities[n]->SetPainScale( painScale );
        entities[n]->PrepareNeuralNetworks();
    }

    NeuralPopulation::Instance().StepAsync( m_parallel );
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
                                                           "energy fill 0..1, scent 0..1, motor copy 0..1, movement (v + 1) / 2 of -1..1, danger per ray 0..1, pain 0..1, "
                                                           "mechanism per ray (boulder 0.25, gate and sweeper 0.5, door 0.75, plate 1); outputs are rates 0..1" }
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
    smart_ptr<Entity> best        = smart_ptr<Entity>( nullptr );
    float             bestFitness = -1.0F;

    for ( const std::vector<Fame>& hall : m_hallOfFame )
    {
        if ( (hall.empty() == false) && (hall.front().fitness > bestFitness) )
        {
            best        = hall.front().entity;
            bestFitness = hall.front().fitness;
        }
    }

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
