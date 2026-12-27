#ifndef ENTITY_MOTION_HPP
#define ENTITY_MOTION_HPP

#include <physics_body.hpp>
#include <thrust/device_vector.h>

class EntityMotion : public PhysicsBody
{
    CODEFRAME_META_CLASS_NAME( "EntityMotion" );
    CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        EntityMotion(codeframe::ObjectNode* parent);
        virtual ~EntityMotion() = default;

        codeframe::Property<float> VelocityForward;
        codeframe::Property<float> VelocityRotation;
        codeframe::Property< thrust::host_vector<float> > MotionVector;
        codeframe::Property<float> EnergyConsumer;
        codeframe::Property<float> MoveCost;
        codeframe::Property<float> MaxForward;
        codeframe::Property<float> MaxRotation;
        codeframe::Property<float> MotorRateFull;
        codeframe::Property< thrust::host_vector<float> > MotionSense;
        codeframe::Property<float> WithdrawalReflex;
        codeframe::Property<float> ScentTaxis;

        // Food seeking reflex input, set before synchronize: scent of both sensors and hunger 0..1
        void SetTaxis( const float left, const float right, const float hunger ) { m_scentLeft = left; m_scentRight = right; m_hunger = hunger; }

        // Pain of the last step 0..1, set before synchronize: any pain starts the withdrawal reflex
        void SetPain( const float pain ) { m_pain = pain; }

        // Bitten: flight reflex, runs away from the attacker for some steps, faster than normal.
        // Away is the direction [m] from the attacker to this creature
        void Startle( const b2Vec2& away, const int steps, const float sprint );

        void synchronize( b2Body& body ) override;

    private:
        // MotionSense layout, measured movement of the body, -1..1 of the maximum
        static constexpr uint32_t SENSE_FORWARD  = 0U;
        static constexpr uint32_t SENSE_ROTATION = 1U;
        static constexpr uint32_t SENSE_CNT      = 2U;

        void MeasureMotion( const b2Body& body );

        // MotionVector layout, one motor neuron per entry
        static constexpr uint32_t MOTOR_TURN_LEFT  = 0U;
        static constexpr uint32_t MOTOR_TURN_RIGHT = 1U;
        static constexpr uint32_t MOTOR_FORWARD    = 2U;
        static constexpr uint32_t MOTOR_CNT        = 3U;

        static constexpr float FLIGHT_TURN_GAIN = 10.0F;  ///< 1/s, how fast the body turns to the flight direction
        static constexpr float SCENT_NOTICED    = 0.02F;  ///< Scent sum below this: nothing to follow, the search goes on
        static constexpr float TAXIS_TURN_GAIN  = 8.0F;   ///< The two sensors are close, a small scent difference must turn the body clearly
        static constexpr int   RUN_STEPS_MIN    = 90;     ///< Search without scent: straight run 1.5 .. 4 s
        static constexpr int   RUN_STEPS_MAX    = 240;
        static constexpr int   TUMBLE_STEPS_MIN = 15;     ///< then a turn 0.25 .. 0.75 s in a random direction
        static constexpr int   TUMBLE_STEPS_MAX = 45;
        static constexpr float TUMBLE_TURN_MIN  = 0.5F;   ///< A tumble turns at least this share of full rotation
        static constexpr float TUMBLE_FORWARD   = 0.3F;   ///< Forward share of the reflex while tumbling
        static constexpr int   STUCK_STEPS      = 30;     ///< Pushing without moving this long (0.5 s): tumble
        static constexpr float STUCK_PUSH       = 0.2F;   ///< Forward command share that counts as pushing
        static constexpr float STUCK_MOVED      = 0.05F;  ///< Measured forward share below this: blocked

        // Next value of the search rhythm, own small generator per creature
        uint32_t NextRandom();
        int      RandomSteps( const int minSteps, const int maxSteps );

        float  m_velocityRotationPrew;
        float  m_velocityForwardPrew;
        float  m_pain;
        float  m_scentLeft    = 0.0F;
        float  m_scentRight   = 0.0F;
        float  m_hunger       = 0.0F;
        uint32_t m_random     = 0U;   ///< Search rhythm generator state, 0 = not seeded yet
        int      m_runSteps   = 0;    ///< Steps left of the straight run
        int      m_tumbleSteps = 0;   ///< Steps left of the turn
        int      m_stuckSteps  = 0;   ///< Steps pushed without moving
        float    m_tumbleTurn = 0.0F; ///< -1 or 1
        int    m_startleSteps = 0;
        b2Vec2 m_away         = b2Vec2( 0.0F, 0.0F );
        float  m_sprint       = 1.0F;
};

#endif // ENTITY_MOTION_HPP
