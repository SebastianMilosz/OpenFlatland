#include "entity_motion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityMotion::EntityMotion(codeframe::ObjectNode* parent) :
    PhysicsBody("Motion", parent),
    VelocityForward ( this, "VelocityForward" , 0.0F  , cPropertyInfo().Kind(KIND_REAL).Description("Manual forward speed [m/s], used when motor neurons are silent") ),
    VelocityRotation( this, "VelocityRotation", 0.0F  , cPropertyInfo().Kind(KIND_REAL).Description("Manual rotation speed [deg/s], used when motor neurons are silent") ),
    MotionVector    ( this, "MotionVector"    , thrust::host_vector<float>(MOTOR_CNT, 0.0F), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("Motor neuron rates 0..1: turn left, turn right, forward")),
    EnergyConsumer  ( this, "EnergyConsumer"  , 0.0F  , cPropertyInfo().Kind(KIND_REAL).ReferencePath("../Energy.Energy").Description("EnergyConsumer") ),
    MoveCost        ( this, "MoveCost"        , 0.15F , cPropertyInfo().Kind(KIND_REAL).Description("Energy used per step at full speed") ),
    MaxForward      ( this, "MaxForward"      , 2.0F  , cPropertyInfo().Kind(KIND_REAL).Description("Forward speed at full motor rate [m/s]") ),
    MaxRotation     ( this, "MaxRotation"     , 180.0F, cPropertyInfo().Kind(KIND_REAL).Description("Rotation speed at full motor rate [deg/s]") ),
    MotorRateFull   ( this, "MotorRateFull"   , 0.12F , cPropertyInfo().Kind(KIND_REAL).Description("Motor neuron firing rate that means full speed") ),
    MotionSense     ( this, "MotionSense"     , thrust::host_vector<float>(SENSE_CNT, 0.0F), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("Measured movement -1..1: forward speed, rotation speed")),
    WithdrawalReflex( this, "WithdrawalReflex", 0.5F  , cPropertyInfo().Kind(KIND_REAL).Description("Built-in escape: while in pain the forward command is at least this, 0 = no reflex") ),
    ScentTaxis      ( this, "ScentTaxis"      , 0.5F  , cPropertyInfo().Kind(KIND_REAL).Description("Built-in food seeking: a hungry creature turns to the stronger scent and moves on, this strong at full hunger. 0 = no reflex") ),
    m_velocityRotationPrew(0.0F),
    m_velocityForwardPrew(0.0F),
    m_pain(0.0F)
{
    //ctor
}

/*****************************************************************************/
/**
  * @brief Antagonistic motor neurons: rotation = left - right, forward = forward rate,
  *        at least the withdrawal reflex while in pain.
  *        Silent neurons mean no movement and no energy cost.
 **
******************************************************************************/
void EntityMotion::synchronize(b2Body& body)
{
    static const float DEGTORAD = 0.0174532925199432957F;

    // Measured before the new command is applied, so it is the result of the last physics step
    MeasureMotion(body);

    // Output layer takes its size from this vector, keep room for all motor neurons
    if (MotionVector.GetConstValue().size() != MOTOR_CNT)
    {
        MotionVector.GetValue().resize(MOTOR_CNT, 0.0F);
    }

    const thrust::host_vector<float>& motor = MotionVector.GetConstValue();

    // Normalized command, rotation -1..1, forward 0..1. Firing rates are sparse,
    // MotorRateFull is the rate meaning full speed
    const float rateFull = std::max((float)MotorRateFull, 0.001F);

    float rotationCmd = std::clamp((motor[MOTOR_TURN_LEFT] - motor[MOTOR_TURN_RIGHT]) / rateFull, -1.0F, 1.0F);
    float forwardCmd  = std::clamp(motor[MOTOR_FORWARD] / rateFull, 0.0F, 1.0F);

    float velocityRotation = rotationCmd * (float)MaxRotation;
    float velocityForward  = forwardCmd  * (float)MaxForward;

    // Manual control while the motor neurons are silent
    if (std::fabs(rotationCmd) <= 0.0F && forwardCmd <= 0.0F)
    {
        velocityRotation = (float)VelocityRotation;
        velocityForward  = (float)VelocityForward;
        rotationCmd = ((float)MaxRotation > 0.0F) ? (velocityRotation / (float)MaxRotation) : 0.0F;
        forwardCmd  = ((float)MaxForward  > 0.0F) ? (velocityForward  / (float)MaxForward ) : 0.0F;
    }

    // Food seeking reflex (chemotaxis): hunger turns the body to the sensor with the stronger
    // scent and moves it on. Added to the brain command, the brain can steer against it.
    // A positive rotation turns toward the right sensor
    const float scentTotal = m_scentLeft + m_scentRight;
    const float taxis      = std::clamp((float)ScentTaxis, 0.0F, 1.0F) * std::clamp(m_hunger, 0.0F, 1.0F);

    // Getting unstuck: the reflex pushed forward last step, but the body hardly moved (a trunk,
    // another creature, a wall). After a while it turns away as in a tumble
    if ((taxis > 0.0F) && (m_tumbleSteps == 0))
    {
        const bool pushed  = (m_velocityForwardPrew > STUCK_PUSH * (float)MaxForward);
        const bool blocked = (MotionSense.GetConstValue().size() == SENSE_CNT) &&
                             (MotionSense.GetConstValue()[SENSE_FORWARD] < STUCK_MOVED);

        m_stuckSteps = (pushed && blocked) ? (m_stuckSteps + 1) : 0;

        if (m_stuckSteps > STUCK_STEPS)
        {
            m_stuckSteps  = 0;
            m_tumbleSteps = RandomSteps(TUMBLE_STEPS_MIN, TUMBLE_STEPS_MAX);
            m_runSteps    = RandomSteps(RUN_STEPS_MIN, RUN_STEPS_MAX);
            m_tumbleTurn  = ((NextRandom() & 1U) != 0U) ? 1.0F : -1.0F;
        }
    }

    if ((taxis > 0.0F) && (m_tumbleSteps > 0))
    {
        // Tumble: turn on the spot a moment, a little forward to slide off an obstacle
        m_tumbleSteps--;
        rotationCmd      = std::clamp(rotationCmd + std::max(taxis, TUMBLE_TURN_MIN) * m_tumbleTurn, -1.0F, 1.0F);
        forwardCmd       = std::max(forwardCmd, TUMBLE_FORWARD * taxis);
        velocityRotation = rotationCmd * (float)MaxRotation;
        velocityForward  = forwardCmd  * (float)MaxForward;
    }
    else if ((taxis > 0.0F) && (scentTotal > SCENT_NOTICED))
    {
        rotationCmd      = std::clamp(rotationCmd + taxis * TAXIS_TURN_GAIN * (m_scentRight - m_scentLeft) / scentTotal, -1.0F, 1.0F);
        forwardCmd       = std::max(forwardCmd, taxis);
        velocityRotation = rotationCmd * (float)MaxRotation;
        velocityForward  = forwardCmd  * (float)MaxForward;
        m_runSteps       = 0; // a new search starts with a run when the scent is lost
    }
    else if (taxis > 0.0F)
    {
        // Search without scent (run and tumble): run straight, then turn a moment in a random
        // direction, run again. Brings a hungry creature into the scent of food elsewhere
        if (m_runSteps > 0)
        {
            m_runSteps--;
        }
        else
        {
            m_tumbleSteps = RandomSteps(TUMBLE_STEPS_MIN, TUMBLE_STEPS_MAX);
            m_runSteps    = RandomSteps(RUN_STEPS_MIN, RUN_STEPS_MAX);
            m_tumbleTurn  = ((NextRandom() & 1U) != 0U) ? 1.0F : -1.0F;
        }

        forwardCmd       = std::max(forwardCmd, taxis);
        velocityRotation = rotationCmd * (float)MaxRotation;
        velocityForward  = forwardCmd  * (float)MaxForward;
    }

    // Withdrawal reflex: any pain pushes forward, out of the hazard, whatever the brain says
    const float reflexCmd = (m_pain > 0.0F) ? std::clamp((float)WithdrawalReflex, 0.0F, 1.0F) : 0.0F;

    if (reflexCmd > forwardCmd)
    {
        forwardCmd      = reflexCmd;
        velocityForward = forwardCmd * (float)MaxForward;
    }

    // Flight reflex after a bite: straight away from the attacker, faster than normal, the body
    // turns into the flight direction. Overrides the brain, as fear does
    if ((m_startleSteps > 0) && ((float)EnergyConsumer > 0.0F) && (m_away.LengthSquared() > 0.0F))
    {
        m_startleSteps--;

        b2Vec2 away = m_away;
        away.Normalize();

        const float wanted = -std::atan2(away.x, away.y); // body angle whose forward is away
        float       turn   = std::remainder(wanted - body.GetAngle(), 2.0F * b2_pi);
        const float limit  = 2.0F * (float)MaxRotation * DEGTORAD;

        turn = std::clamp(turn * FLIGHT_TURN_GAIN, -limit, limit);

        body.SetLinearVelocity((float)MaxForward * m_sprint * away);
        body.SetAngularVelocity(turn);

        m_velocityRotationPrew = turn / DEGTORAD;
        m_velocityForwardPrew  = (float)MaxForward * m_sprint;

        // Sprinting is expensive
        EnergyConsumer = std::max((float)EnergyConsumer - 2.0F * (float)MoveCost * m_sprint, 0.0F);
        return;
    }

    const bool wantsToMove = (std::fabs(velocityRotation) > 0.0F) || (std::fabs(velocityForward) > 0.0F);

    if (wantsToMove && ((float)EnergyConsumer > 0.0F))
    {
        float  angle(-body.GetAngle());
        b2Vec2 velocityDirection(std::sin(angle) * velocityForward , std::cos(angle) * velocityForward);

        body.SetLinearVelocity(velocityDirection);
        body.SetAngularVelocity(velocityRotation * DEGTORAD);

        m_velocityRotationPrew = velocityRotation;
        m_velocityForwardPrew  = velocityForward;

        // Faster movement costs more energy
        const float cost = (float)MoveCost * (std::fabs(rotationCmd) + std::fabs(forwardCmd));
        EnergyConsumer = std::max((float)EnergyConsumer - cost, 0.0F);
    }
    else if (std::fabs(m_velocityRotationPrew) > 0.0F || std::fabs(m_velocityForwardPrew) > 0.0F)
    {
        // Stop when there is no command or no energy left
        body.SetLinearVelocity(b2Vec2(0.0F,0.0F));
        body.SetAngularVelocity(0.0F);
        m_velocityRotationPrew = 0.0F;
        m_velocityForwardPrew  = 0.0F;
    }
}

/*****************************************************************************/
/**
  * @brief Real movement after physics (walls, no energy), not the command
 **
******************************************************************************/
void EntityMotion::MeasureMotion( const b2Body& body )
{
    static const float RADTODEG = 57.295779513082320876F;

    const float  angle   = -body.GetAngle();
    const b2Vec2 heading( std::sin(angle), std::cos(angle) ); // same convention as the motion command
    const b2Vec2 velocity = body.GetLinearVelocity();

    const float forwardSpeed  = velocity.x * heading.x + velocity.y * heading.y;
    const float rotationSpeed = body.GetAngularVelocity() * RADTODEG;

    thrust::host_vector<float>& sense = MotionSense.GetValue();

    if (sense.size() != SENSE_CNT)
    {
        sense.resize(SENSE_CNT, 0.0F);
    }

    sense[SENSE_FORWARD]  = ((float)MaxForward  > 0.0F) ? std::clamp(forwardSpeed  / (float)MaxForward , -1.0F, 1.0F) : 0.0F;
    sense[SENSE_ROTATION] = ((float)MaxRotation > 0.0F) ? std::clamp(rotationSpeed / (float)MaxRotation, -1.0F, 1.0F) : 0.0F;
}

/*****************************************************************************/
/**
  * @brief A new bite renews the flight and its direction
 **
******************************************************************************/
void EntityMotion::Startle( const b2Vec2& away, const int steps, const float sprint )
{
    m_startleSteps = std::max( steps, 0 );
    m_away         = away;
    m_sprint       = std::max( sprint, 1.0F );
}

/*****************************************************************************/
/**
  * @brief Xorshift, seeded from the address: every creature its own rhythm
 **
******************************************************************************/
uint32_t EntityMotion::NextRandom()
{
    if (m_random == 0U)
    {
        m_random = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(this) >> 4U) | 1U;
    }

    m_random ^= m_random << 13U;
    m_random ^= m_random >> 17U;
    m_random ^= m_random << 5U;
    return m_random;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
int EntityMotion::RandomSteps( const int minSteps, const int maxSteps )
{
    const uint32_t span = static_cast<uint32_t>(std::max(maxSteps - minSteps, 0)) + 1U;
    return minSteps + static_cast<int>(NextRandom() % span);
}
