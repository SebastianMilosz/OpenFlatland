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

        // Pain of the last step 0..1, set before synchronize: any pain starts the withdrawal reflex
        void SetPain( const float pain ) { m_pain = pain; }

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

        float m_velocityRotationPrew;
        float m_velocityForwardPrew;
        float m_pain;
};

#endif // ENTITY_MOTION_HPP
