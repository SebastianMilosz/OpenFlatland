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

        void synchronize( b2Body& body ) override;

    private:
        // MotionVector layout, one motor neuron per entry
        static constexpr uint32_t MOTOR_TURN_LEFT  = 0U;
        static constexpr uint32_t MOTOR_TURN_RIGHT = 1U;
        static constexpr uint32_t MOTOR_FORWARD    = 2U;
        static constexpr uint32_t MOTOR_CNT        = 3U;

        float m_velocityRotationPrew;
        float m_velocityForwardPrew;
};

#endif // ENTITY_MOTION_HPP
