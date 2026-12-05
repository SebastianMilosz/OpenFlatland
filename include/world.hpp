#ifndef WORLD_H
#define WORLD_H

#include <box2d/box2d.h>
#include <SFML/Graphics.hpp>
#include <serializable_object.hpp>

#include "entity.hpp"
#include "const_element.hpp"
#include "energy_point.hpp"
#include "drawable_object.hpp"

class World : public codeframe::Object, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "World" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 World( const std::string& name, ObjectNode* parent );
        virtual ~World() = default;

        codeframe::Property<bool> ScentBlockedByWalls;

        void AddShell( smart_ptr<Entity>       entity );
		void DelShell( smart_ptr<Entity>       entity );
        void AddConst( smart_ptr<ConstElement> constElement );
        void DelConst( smart_ptr<ConstElement> constElement );

        bool PhysisStep(sf::RenderWindow& window);

        void draw(sf::RenderTarget& target, sf::RenderStates states) const override;
        void synchronize();

        EntityShell* MouseDown(const float x, const float y); // picked creature or nullptr
        void MouseUp(const float x, const float y);
        void MouseMove(const float x, const float y);

    protected:

    private:
        b2Body* GetBodyAtMouse(const float x, const float y);
        void DestroyBody( PhysicsBody::sDescriptor& desc );
        void CalculateRays();
        void CalculateScent();

        b2Body*         m_GroundBody;
        b2MouseJoint*   m_MouseJoint;
        b2MouseJointDef m_JointDef;
        b2Vec2          m_Gravity;
        b2World         m_World;
        bool_t          m_entitySelMode;
};

#endif // WORLD_H
