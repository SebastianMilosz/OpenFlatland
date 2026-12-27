#ifndef ENTITY_SCENT_HPP_INCLUDED
#define ENTITY_SCENT_HPP_INCLUDED

#include <physics_body.hpp>
#include <thrust/device_vector.h>

/*****************************************************************************/
/**
  * @brief Smell of energy sources at two sensors (front left, front right).
  *        The difference gives the direction, a rising value means the
  *        creature gets closer to food.
 **
******************************************************************************/
class EntityScent : public PhysicsBody
{
    CODEFRAME_META_CLASS_NAME( "EntityScent" );
    CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
        EntityScent(codeframe::ObjectNode* parent);
        virtual ~EntityScent() = default;

        codeframe::Property< thrust::host_vector<float> > ScentVector;
        codeframe::Property<float>                        Range;
        codeframe::Property<float>                        RewardGain;
        codeframe::Property<float>                        SensorDistance;
        codeframe::Property<float>                        SensorAngle;

        void  SetScent(const float left, const float right);
        float GetTotal() const;
        float GetLeft() const;
        float GetRight() const;

        // Where the sensors were in the last step [px], for the debug view
        void SetSensorPoints(const b2Vec2& left, const b2Vec2& right) { m_sensorLeft = left; m_sensorRight = right; }
        const b2Vec2& GetSensorLeft() const { return m_sensorLeft; }
        const b2Vec2& GetSensorRight() const { return m_sensorRight; }

        void synchronize( b2Body& body ) override;

    private:
        static constexpr uint32_t SENSOR_LEFT  = 0U;
        static constexpr uint32_t SENSOR_RIGHT = 1U;
        static constexpr uint32_t SENSOR_CNT   = 2U;
        static constexpr float    SMELL_FOLLOW = 0.1F;  ///< Share of the change taken per step: about 0.25 s to follow a jump

        b2Vec2 m_sensorLeft  = b2Vec2(0.0F, 0.0F);
        b2Vec2 m_sensorRight = b2Vec2(0.0F, 0.0F);
};

#endif // ENTITY_SCENT_HPP_INCLUDED
