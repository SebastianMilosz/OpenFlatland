#ifndef ENTITYVISION_HPP_INCLUDED
#define ENTITYVISION_HPP_INCLUDED

#include <box2d/box2d.h>
#include <serializable_object.hpp>
#include <thrust/device_vector.h>

#include <vector>

#include "physics_body.hpp"
#include "colorize_circle_shape.hpp"
#include "entity_vision_node.hpp"

class EntityVision : public codeframe::Object, public EntityVisionNode, public sf::Transformable
{
        CODEFRAME_META_CLASS_NAME( "EntityVision" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
         EntityVision(codeframe::ObjectNode* parent);
         EntityVision(const EntityVision& other);
        ~EntityVision();

        codeframe::Property<bool                          > DrawRays;
        codeframe::Property<unsigned int                  > RaysCnt;
        codeframe::Property<unsigned int                  > RaysSize;
        codeframe::Property<int                           > RaysStartingAngle;
        codeframe::Property<int                           > RaysEndingAngle;
        codeframe::Property< thrust::host_vector<RayData> > VisionVector;
        codeframe::Property< thrust::host_vector<float>   > DangerVector;  ///< Per ray 0..1, red over green and blue of the hit (hazard = 1)
        codeframe::Property< thrust::host_vector<float>   > MechanismVector; ///< Per ray, kind of moving part hit: boulder 0.25, gate and sweeper 0.5, door 0.75, plate 1, else 0

        const thrust::host_vector<RayData>& GetConstVisionVector() const override;
              thrust::host_vector<RayData>& GetVisionVector() override;

        const thrust::host_vector<float>& GetConstDangerVector() const { return m_dangerDataVector; }
              thrust::host_vector<float>& GetDangerVector() { return m_dangerDataVector; }

        const thrust::host_vector<float>& GetConstMechanismVector() const { return m_mechanismDataVector; }
              thrust::host_vector<float>& GetMechanismVector() { return m_mechanismDataVector; }

        // Fixed meaning of the hit colour (RGBA integer), 0 for walls, food, creatures and a miss
        static float DangerSignal(const uint32_t fixture);

        void CastRays(b2World& world, const b2Vec2& p1);

        virtual void setPosition(sf::Vector2f position);
        virtual void setRotation(sf::Angle angle);

    protected:
        virtual void SetRaysStartingAngle(const int value);
        virtual void SetRaysEndingAngle(const int value);

        virtual void StartFrame();
        virtual void AddRay(EntityVision::Ray ray);
        virtual void EndFrame();

#ifdef ENTITY_VISION_DEBUG
        virtual void AddDirectionRay(EntityVision::Ray ray);
#endif // ENTITY_VISION_DEBUG

        virtual void SetRaysCnt(const unsigned int cnt);

        std::vector<EntityVision::Ray> m_visionVector;
        thrust::host_vector<RayData> m_visionDataVector;
        thrust::host_vector<float>   m_dangerDataVector;
        thrust::host_vector<float>   m_mechanismDataVector;

    private:
        static constexpr float NUMBER_PI = 3.141592654F;
        static constexpr float TO_RADIAN(const float dg) { return dg * (NUMBER_PI/180.0F); }

        class RayCastCallback : public b2RayCastCallback
        {
            public:
                inline void Reset()
                {
                    m_hit = false;
                    m_fixture = 0xFFFFFFFFU;
                    m_tag = 0.0F;
                }

                RayCastCallback()
                {
                    Reset();
                }

                float ReportFixture( b2Fixture* fixture, const b2Vec2& point,
                                     const b2Vec2& normal, const float fraction )
                {
                    m_hit    = true;
                    m_point  = point;
                    m_normal = normal;
                    m_tag    = 0.0F;

                    PhysicsBody* physicsBody = static_cast<PhysicsBody*>( fixture->GetBody()->GetUserData() );

                    if ( (PhysicsBody*)nullptr != physicsBody )
                    {
                        m_fixture = physicsBody->GetColor().toInteger();
                        m_tag     = physicsBody->VisionTag();
                    }
                    return fraction;
                }

                bool     WasHit() const { return m_hit; }
                b2Vec2   HitPoint() const { return m_point; }
                uint32_t Fixture() const { return m_fixture; }
                float    Tag() const { return m_tag; }

            private:
                bool     m_hit;
                b2Vec2   m_point;
                b2Vec2   m_normal;
                uint32_t m_fixture;
                float    m_tag;
        };

        RayCastCallback m_rayCastCallback;
};

#endif // ENTITYVISION_HPP_INCLUDED
